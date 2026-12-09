from __future__ import annotations

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.database import (
    get_analysis_by_job_id,
    get_cached_analysis,
    init_db,
    save_analysis,
    update_job_status,
)
from app.gap_evaluator import evaluate_candidate
from app.github_ingestor import ingest_github_repos
from app.jd_parser import load_project_env, parse_job_description
from app.schemas import AnalysisRequest, AnalysisResponse

logger = logging.getLogger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_project_env()
    init_db()
    yield


app = FastAPI(
    title="SkillBridge API",
    description="Evidence-based GitHub competency verification against job descriptions.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _run_analysis_pipeline(
    job_id: str,
    github_username: str,
    job_description: str,
) -> None:
    """Execute ingestion, JD parsing, vector indexing, and LLM-as-a-Judge evaluation."""
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            ingest_future = executor.submit(ingest_github_repos, github_username)
            jd_future = executor.submit(parse_job_description, job_description)
            chunks = ingest_future.result()
            requirements = jd_future.result()

        if not requirements:
            update_job_status(
                job_id=job_id,
                status="failed",
                error="Could not extract technical requirements from the job description.",
            )
            return

        readiness_score, results = evaluate_candidate(chunks, requirements)
        verified_count = sum(1 for item in results if item.status == "Verified")
        partial_count = sum(1 for item in results if item.status == "Partial")
        missing_count = sum(1 for item in results if item.status == "Missing")

        completed_response = AnalysisResponse(
            job_id=job_id,
            status="completed",
            github_username=github_username,
            readiness_score=readiness_score,
            verified_count=verified_count,
            partial_count=partial_count,
            missing_count=missing_count,
            results=results,
            error=None,
        )
        save_analysis(completed_response, job_description)
    except Exception as exc:
        logger.exception("Analysis pipeline failed for job %s", job_id)
        update_job_status(
            job_id=job_id,
            status="failed",
            error=str(exc),
        )


@app.post("/api/analyze", response_model=AnalysisResponse)
def start_analysis(
    request: AnalysisRequest,
    background_tasks: BackgroundTasks,
) -> AnalysisResponse:
    """Start or return a cached readiness analysis for a GitHub username and JD."""
    username = request.github_username.strip()
    jd_text = request.job_description.strip()

    if not username:
        raise HTTPException(status_code=400, detail="GitHub username is required.")
    if not jd_text:
        raise HTTPException(status_code=400, detail="Job description is required.")

    if not request.force_refresh:
        cached = get_cached_analysis(username, request.job_description)
        if cached is not None:
            return cached

    job_id = str(uuid.uuid4())
    initial_response = AnalysisResponse(
        job_id=job_id,
        status="processing",
        github_username=username,
        readiness_score=0.0,
        verified_count=0,
        partial_count=0,
        missing_count=0,
        results=[],
        error=None,
    )
    save_analysis(initial_response, request.job_description)
    background_tasks.add_task(
        _run_analysis_pipeline,
        job_id,
        username,
        jd_text,
    )
    return initial_response


@app.get("/api/status/{job_id}", response_model=AnalysisResponse)
def get_analysis_status(job_id: str) -> AnalysisResponse:
    """Return the current AnalysisResponse state for a given job_id."""
    analysis = get_analysis_by_job_id(job_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail=f"Analysis job '{job_id}' not found.")
    return analysis


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

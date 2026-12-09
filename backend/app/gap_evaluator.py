from __future__ import annotations

import logging
import threading
from typing import Literal, Optional

from google import genai
from pydantic import BaseModel, Field

from app.jd_parser import create_genai_client, generate_structured_json
from app.schemas import CodeChunk, JDRequirement, SkillMatchResult
from app.vector_store import CodeVectorIndex

logger = logging.getLogger(__name__)

MAX_SNIPPET_CHARS = 1500
JUDGE_BATCH_SIZE = 8

STATUS_SCORES: dict[str, float] = {
    "Verified": 1.0,
    "Partial": 0.5,
    "Missing": 0.0,
}


class _JudgeDecision(BaseModel):
    status: Literal["Verified", "Partial", "Missing"] = Field(
        description="Verified if genuinely implemented, Partial if manifest-only/boilerplate, Missing if absent."
    )
    evidence_url: Optional[str] = Field(
        default=None,
        description="Exact GitHub URL of the strongest supporting snippet, or null if Missing.",
    )
    code_snippet: Optional[str] = Field(
        default=None,
        description="Relevant code excerpt from the best matching snippet, or null if Missing.",
    )
    explanation: str = Field(
        description="Concise technical justification referencing observed code or absence of evidence."
    )
    remediation_task: Optional[str] = Field(
        default=None,
        description="Actionable coding task referencing one of the candidate's real repositories when Partial or Missing.",
    )


class _BatchJudgeDecision(_JudgeDecision):
    requirement_id: str = Field(description="Exact requirement id being evaluated.")


class _BatchJudgeResponse(BaseModel):
    decisions: list[_BatchJudgeDecision]


def _format_evidence(chunks: list[CodeChunk]) -> str:
    if not chunks:
        return "No matching code chunks were retrieved from the candidate's repositories."

    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        snippet = chunk.content[:MAX_SNIPPET_CHARS]
        blocks.append(
            f"--- Snippet {idx} ---\n"
            f"Repo: {chunk.repo_name}\n"
            f"File: {chunk.file_path} (Lines {chunk.start_line}-{chunk.end_line})\n"
            f"Chunk Type: {chunk.chunk_type}\n"
            f"Language: {chunk.language}\n"
            f"GitHub URL: {chunk.github_url}\n"
            f"Code:\n{snippet}"
        )
    return "\n\n".join(blocks)


def _ensure_repo_reference(task: Optional[str], skill: str, repo_names: list[str]) -> str:
    base_task = (task or "").strip()
    if not repo_names:
        return base_task or f"Create a dedicated project implementing {skill} with automated tests."

    if any(repo in base_task for repo in repo_names):
        return base_task

    target_repo = repo_names[0]
    if base_task:
        if len(base_task) > 1 and base_task[0].isupper() and base_task[1].islower():
            base_task = f"{base_task[0].lower()}{base_task[1:]}"
        return f"In `{target_repo}`, {base_task}"
    return (
        f"In `{target_repo}`, add a production-ready implementation of {skill} "
        "with unit tests and clear documentation."
    )


def _finalize_result(
    requirement: JDRequirement,
    retrieved_chunks: list[CodeChunk],
    decision: _JudgeDecision,
    repo_names: list[str],
) -> SkillMatchResult:
    status = decision.status
    score = STATUS_SCORES[status]
    evidence_url = decision.evidence_url
    code_snippet = decision.code_snippet
    remediation_task: Optional[str] = None

    if status == "Verified":
        best_chunk = retrieved_chunks[0]
        if not evidence_url:
            evidence_url = best_chunk.github_url
        if not code_snippet:
            code_snippet = best_chunk.content[:1000]
    elif status == "Partial":
        best_chunk = retrieved_chunks[0]
        if not evidence_url:
            evidence_url = best_chunk.github_url
        if not code_snippet:
            code_snippet = best_chunk.content[:600]
        remediation_task = _ensure_repo_reference(
            decision.remediation_task, requirement.skill, repo_names
        )
    else:
        evidence_url = None
        code_snippet = None
        remediation_task = _ensure_repo_reference(
            decision.remediation_task, requirement.skill, repo_names
        )

    return SkillMatchResult(
        skill=requirement.skill,
        category=requirement.category,
        priority_weight=requirement.weight,
        status=status,
        score=score,
        evidence_url=evidence_url,
        code_snippet=code_snippet,
        explanation=decision.explanation.strip(),
        remediation_task=remediation_task,
    )


def _judge_single(
    requirement: JDRequirement,
    retrieved_chunks: list[CodeChunk],
    repo_names: list[str],
    genai_client: genai.Client,
    model_name: Optional[str],
    shared_state: dict[str, str],
    state_lock: threading.Lock,
) -> SkillMatchResult:
    repo_list_str = ", ".join(repo_names) if repo_names else "none"
    evidence_str = _format_evidence(retrieved_chunks)

    prompt = (
        "You are a strict technical interviewer acting as an LLM-as-a-Judge.\n"
        "Evaluate whether the candidate's retrieved GitHub code proves competency for the specific job requirement.\n\n"
        f"Requirement Skill: {requirement.skill}\n"
        f"Category: {requirement.category}\n"
        f"Description: {requirement.description}\n"
        f"Candidate Repositories: {repo_list_str}\n\n"
        "Grading Rubric:\n"
        "- 'Verified': Genuine, functional implementation of THIS specific skill/technology exists in source code "
        "(or executable config like Dockerfile / CI workflow when the requirement itself is infrastructure/CI). "
        "Do NOT count code in an unrelated language/framework as satisfying a specific technology requirement. "
        "You MUST return the exact GitHub URL from the best snippet as evidence_url and the relevant code excerpt as code_snippet.\n"
        "- 'Partial': Only listed as a dependency in manifest files (package.json, requirements.txt, pom.xml), "
        "mentioned in README.md, or consists only of trivial boilerplate without real usage.\n"
        "- 'Missing': None of the retrieved snippets demonstrate this skill.\n\n"
        "Remediation Rule:\n"
        "- If status is 'Partial' or 'Missing', provide a concrete, actionable remediation_task that "
        "explicitly names one of the candidate's actual repositories listed above.\n"
        "- If status is 'Verified', set remediation_task to null.\n\n"
        f"Retrieved Evidence:\n{evidence_str}"
    )

    decision = generate_structured_json(
        genai_client=genai_client,
        prompt=prompt,
        schema_cls=_JudgeDecision,
        primary_model=model_name,
        shared_state=shared_state,
        state_lock=state_lock,
    )
    return _finalize_result(requirement, retrieved_chunks, decision, repo_names)


def _judge_batch(
    batch_items: list[tuple[JDRequirement, list[CodeChunk]]],
    repo_names: list[str],
    genai_client: genai.Client,
    model_name: Optional[str],
    shared_state: dict[str, str],
    state_lock: threading.Lock,
) -> dict[str, SkillMatchResult]:
    repo_list_str = ", ".join(repo_names) if repo_names else "none"
    sections: list[str] = []
    for req, chunks in batch_items:
        sections.append(
            f"=== Requirement ID: {req.id} ===\n"
            f"Skill: {req.skill}\n"
            f"Category: {req.category}\n"
            f"Description: {req.description}\n"
            f"Retrieved Evidence:\n{_format_evidence(chunks)}"
        )

    prompt = (
        "You are a strict technical interviewer acting as an LLM-as-a-Judge.\n"
        "Evaluate EACH requirement below independently against its retrieved GitHub code evidence.\n\n"
        f"Candidate Repositories: {repo_list_str}\n\n"
        "Grading Rubric (apply per requirement_id):\n"
        "- 'Verified': Genuine, functional implementation of THAT specific skill/technology exists in source code "
        "(or executable config like Dockerfile / CI workflow when the requirement itself is infrastructure/CI). "
        "Do NOT count code in an unrelated language/framework as satisfying a specific technology requirement. "
        "You MUST return the exact GitHub URL from the best snippet as evidence_url and the relevant code excerpt as code_snippet.\n"
        "- 'Partial': Only listed as a dependency in manifest files (package.json, requirements.txt, pom.xml), "
        "mentioned in README.md, or consists only of trivial boilerplate without real usage.\n"
        "- 'Missing': None of the retrieved snippets demonstrate this skill.\n\n"
        "Remediation Rule:\n"
        "- If status is 'Partial' or 'Missing', provide a concrete, actionable remediation_task that "
        "explicitly names one of the candidate's actual repositories listed above.\n"
        "- If status is 'Verified', set remediation_task to null.\n\n"
        "Return one decision object per requirement_id.\n\n"
        + "\n\n".join(sections)
    )

    batch_resp = generate_structured_json(
        genai_client=genai_client,
        prompt=prompt,
        schema_cls=_BatchJudgeResponse,
        primary_model=model_name,
        shared_state=shared_state,
        state_lock=state_lock,
    )

    req_map = {req.id: (req, chunks) for req, chunks in batch_items}
    results_by_id: dict[str, SkillMatchResult] = {}
    for decision in batch_resp.decisions:
        if decision.requirement_id in req_map:
            req, chunks = req_map[decision.requirement_id]
            results_by_id[req.id] = _finalize_result(req, chunks, decision, repo_names)

    # Fallback individually for any requirement ID omitted by the model
    for req, chunks in batch_items:
        if req.id not in results_by_id:
            results_by_id[req.id] = _judge_single(
                req, chunks, repo_names, genai_client, model_name, shared_state, state_lock
            )

    return results_by_id


def evaluate_candidate(
    chunks: list[CodeChunk],
    requirements: list[JDRequirement],
    genai_client: Optional[genai.Client] = None,
    vector_index: Optional[CodeVectorIndex] = None,
    model: Optional[str] = None,
) -> tuple[float, list[SkillMatchResult]]:
    """Evaluate a candidate's CodeChunks against parsed JDRequirements."""
    if not requirements:
        return 0.0, []

    client = genai_client or create_genai_client()
    index = vector_index or CodeVectorIndex(chunks=chunks, genai_client=client)
    repo_names = sorted({chunk.repo_name for chunk in chunks if chunk.repo_name})

    retrieved_per_req = [index.query_skill(req, top_k=4) for req in requirements]

    results_by_id: dict[str, SkillMatchResult] = {}
    to_judge: list[tuple[JDRequirement, list[CodeChunk]]] = []

    for req, retrieved in zip(requirements, retrieved_per_req):
        if not retrieved:
            results_by_id[req.id] = SkillMatchResult(
                skill=req.skill,
                category=req.category,
                priority_weight=req.weight,
                status="Missing",
                score=0.0,
                evidence_url=None,
                code_snippet=None,
                explanation="No matching code or configuration files were found in the candidate's repositories.",
                remediation_task=_ensure_repo_reference(None, req.skill, repo_names),
            )
        else:
            to_judge.append((req, retrieved))

    shared_state: dict[str, str] = {}
    state_lock = threading.Lock()

    for start in range(0, len(to_judge), JUDGE_BATCH_SIZE):
        batch = to_judge[start : start + JUDGE_BATCH_SIZE]
        batch_results = _judge_batch(
            batch_items=batch,
            repo_names=repo_names,
            genai_client=client,
            model_name=model,
            shared_state=shared_state,
            state_lock=state_lock,
        )
        results_by_id.update(batch_results)

    final_results = [results_by_id[req.id] for req in requirements]
    total_weight = sum(req.weight for req in requirements)
    weighted_sum = sum(
        req.weight * res.score for req, res in zip(requirements, final_results)
    )
    readiness_score = round((weighted_sum / total_weight) * 100, 1) if total_weight > 0 else 0.0

    return readiness_score, final_results

from __future__ import annotations

import hashlib
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from app.schemas import AnalysisResponse

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "skillbridge.db"


def _resolve_db_path(db_path: Optional[Path | str] = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("SKILLBRIDGE_DB_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


def hash_job_description(job_description: str) -> str:
    """Return the SHA-256 hex digest of a job description."""
    return hashlib.sha256(job_description.encode("utf-8")).hexdigest()


@contextmanager
def _connect(db_path: Optional[Path | str] = None) -> Iterator[sqlite3.Connection]:
    resolved = _resolve_db_path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Optional[Path | str] = None) -> None:
    """Initialize SQLite tables and indexes if they do not exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                job_id TEXT PRIMARY KEY,
                github_username TEXT NOT NULL,
                jd_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_analyses_cache_lookup
            ON analyses (github_username, jd_hash, status, updated_at)
            """
        )


def get_cached_analysis(
    github_username: str,
    job_description: str,
    db_path: Optional[Path | str] = None,
) -> Optional[AnalysisResponse]:
    """Return the latest completed AnalysisResponse for (username.lower(), sha256(jd))."""
    init_db(db_path)
    normalized_user = github_username.strip().lower()
    jd_hash = hash_job_description(job_description)

    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT response_json
            FROM analyses
            WHERE github_username = ? AND jd_hash = ? AND status = 'completed'
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (normalized_user, jd_hash),
        ).fetchone()

    if row is None:
        return None
    return AnalysisResponse.model_validate_json(row["response_json"])


def get_analysis_by_job_id(
    job_id: str,
    db_path: Optional[Path | str] = None,
) -> Optional[AnalysisResponse]:
    """Retrieve an AnalysisResponse by job_id."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT response_json FROM analyses WHERE job_id = ?",
            (job_id,),
        ).fetchone()

    if row is None:
        return None
    return AnalysisResponse.model_validate_json(row["response_json"])


def save_analysis(
    response: AnalysisResponse,
    job_description: str,
    db_path: Optional[Path | str] = None,
) -> None:
    """Insert or update an AnalysisResponse record in SQLite."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    normalized_user = response.github_username.strip().lower()
    jd_hash = hash_job_description(job_description)
    payload_json = response.model_dump_json()

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO analyses (
                job_id, github_username, jd_hash, status, response_json, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                github_username = excluded.github_username,
                jd_hash = excluded.jd_hash,
                status = excluded.status,
                response_json = excluded.response_json,
                updated_at = excluded.updated_at
            """,
            (
                response.job_id,
                normalized_user,
                jd_hash,
                response.status,
                payload_json,
                now_iso,
                now_iso,
            ),
        )


def update_job_status(
    job_id: str,
    status: str,
    response: Optional[AnalysisResponse] = None,
    error: Optional[str] = None,
    db_path: Optional[Path | str] = None,
) -> Optional[AnalysisResponse]:
    """Update the status (and optional payload/error) of an existing job."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()

    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT response_json FROM analyses WHERE job_id = ?",
            (job_id,),
        ).fetchone()

        if row is None and response is None:
            return None

        if response is not None:
            updated = response.model_copy(
                update={
                    "status": status,
                    "error": error if error is not None else response.error,
                }
            )
        else:
            existing = AnalysisResponse.model_validate_json(row["response_json"])
            updated = existing.model_copy(
                update={
                    "status": status,
                    "error": error if error is not None else existing.error,
                }
            )

        conn.execute(
            """
            UPDATE analyses
            SET status = ?, response_json = ?, updated_at = ?
            WHERE job_id = ?
            """,
            (updated.status, updated.model_dump_json(), now_iso, job_id),
        )
        return updated

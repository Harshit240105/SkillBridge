from typing import Literal, Optional

from pydantic import BaseModel


class CodeChunk(BaseModel):
    """Represents a parsed code snippet extracted from a GitHub repository."""

    repo_name: str
    file_path: str
    start_line: int
    end_line: int
    language: str
    chunk_type: str
    content: str
    github_url: str


class JDRequirement(BaseModel):
    """Represents a single structured requirement extracted from a job description."""

    id: str
    skill: str
    category: Literal["must_have", "architecture_pattern", "nice_to_have"]
    weight: float
    description: str


class SkillMatchResult(BaseModel):
    """Evaluation result matching a job requirement against candidate code evidence."""

    skill: str
    category: str
    priority_weight: float
    status: Literal["Verified", "Partial", "Missing"]
    score: float
    evidence_url: Optional[str] = None
    code_snippet: Optional[str] = None
    explanation: str
    remediation_task: Optional[str] = None


class AnalysisRequest(BaseModel):
    """Request payload to start a SkillBridge gap analysis."""

    github_username: str
    job_description: str
    force_refresh: bool = False


class AnalysisResponse(BaseModel):
    """Response payload representing the state and results of a gap analysis job."""

    job_id: str
    status: Literal["processing", "completed", "failed"]
    github_username: str
    readiness_score: float
    verified_count: int
    partial_count: int
    missing_count: int
    results: list[SkillMatchResult]
    error: Optional[str] = None

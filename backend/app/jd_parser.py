from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Literal, Optional, Type, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.schemas import JDRequirement

logger = logging.getLogger(__name__)

ROOT_ENV_PATH = Path(__file__).resolve().parent.parent.parent / ".env"

# Note: gemini-3.5-flash-lite / gemini-3.8-flash are used in place of deprecated gemini-2.5-flash,
# with automatic failover across current models on 503/429 spikes.
MODEL_FALLBACK_ORDER: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
)
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", MODEL_FALLBACK_ORDER[0])

CATEGORY_WEIGHTS: dict[str, float] = {
    "must_have": 2.0,
    "architecture_pattern": 1.5,
    "nice_to_have": 1.0,
}

_ModelT = TypeVar("_ModelT", bound=BaseModel)


class _ExtractedRequirement(BaseModel):
    skill: str = Field(description="Concise technical skill, tool, or pattern name.")
    category: Literal["must_have", "architecture_pattern", "nice_to_have"] = Field(
        description="Priority classification from the job description."
    )
    description: str = Field(
        description="Clear, verifiable technical expectation extracted from the JD."
    )


class _JDExtractionResponse(BaseModel):
    requirements: list[_ExtractedRequirement]


def load_project_env() -> None:
    """Load environment variables from the project root .env file if present."""
    if ROOT_ENV_PATH.exists():
        load_dotenv(dotenv_path=ROOT_ENV_PATH)
    else:
        load_dotenv()


def create_genai_client(api_key: Optional[str] = None) -> genai.Client:
    """Create a Gemini client with bounded timeout and short retry settings."""
    load_project_env()
    resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
    http_options = types.HttpOptions(
        timeout=45000,
        retry_options=types.HttpRetryOptions(
            attempts=3,
            initial_delay=1.0,
            max_delay=4.0,
        ),
    )
    if resolved_key:
        return genai.Client(api_key=resolved_key, http_options=http_options)
    return genai.Client(http_options=http_options)


def _is_failover_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    failover_markers = (
        "503",
        "429",
        "404",
        "unavailable",
        "resource_exhausted",
        "not_found",
        "high demand",
        "overloaded",
        "rate limit",
        "timeout",
    )
    return any(marker in msg for marker in failover_markers)


def _candidate_models(primary_model: Optional[str] = None) -> list[str]:
    start_model = (primary_model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)).strip()
    ordered: list[str] = []
    for m in (start_model, *MODEL_FALLBACK_ORDER):
        if m and m not in ordered:
            ordered.append(m)
    return ordered


def generate_structured_json(
    genai_client: genai.Client,
    prompt: str,
    schema_cls: Type[_ModelT],
    primary_model: Optional[str] = None,
    shared_state: Optional[dict[str, str]] = None,
    state_lock: Optional[threading.Lock] = None,
) -> _ModelT:
    """Call Gemini structured JSON generation with fast failover across current models."""
    active_primary = primary_model
    if shared_state is not None and state_lock is not None:
        with state_lock:
            active_primary = shared_state.get("model") or active_primary

    models_to_try = _candidate_models(active_primary)
    last_exc: Optional[Exception] = None

    for idx, model_name in enumerate(models_to_try):
        try:
            response = genai_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                    temperature=0.1,
                ),
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, schema_cls):
                result = parsed
            elif isinstance(parsed, dict):
                result = schema_cls.model_validate(parsed)
            else:
                raw_text = (getattr(response, "text", None) or "").strip()
                if not raw_text:
                    raise ValueError(f"Gemini ({model_name}) returned an empty response.")
                result = schema_cls.model_validate_json(raw_text)

            if shared_state is not None and state_lock is not None:
                with state_lock:
                    shared_state["model"] = model_name
            return result
        except Exception as exc:
            last_exc = exc
            has_next = idx + 1 < len(models_to_try)
            if has_next and _is_failover_error(exc):
                logger.warning(
                    "Model %s failed (%s); failing over to %s.",
                    model_name,
                    exc,
                    models_to_try[idx + 1],
                )
                continue
            raise

    assert last_exc is not None
    raise last_exc


def parse_job_description(
    jd_text: str,
    client: Optional[genai.Client] = None,
    model: Optional[str] = None,
) -> list[JDRequirement]:
    """Extract 8 to 15 atomic technical competencies from a job description."""
    if not jd_text or not jd_text.strip():
        raise ValueError("Job description text cannot be empty.")

    genai_client = client or create_genai_client()

    prompt = (
        "Analyze the following job description and extract between 8 and 15 atomic, "
        "technically verifiable engineering competencies.\n"
        "Rules:\n"
        "- Each requirement must represent one specific technology, framework, language, "
        "tool, or engineering/architecture pattern that can be verified in code.\n"
        "- Classify each item into exactly one category:\n"
        "  * 'must_have': Core required languages, frameworks, databases, or tools.\n"
        "  * 'architecture_pattern': System design, testing, CI/CD, API, security, or "
        "scalability patterns emphasized in the role.\n"
        "  * 'nice_to_have': Preferred, bonus, or optional skills.\n"
        "- Do not include generic soft skills.\n\n"
        f"Job Description:\n{jd_text.strip()}"
    )

    extracted = generate_structured_json(
        genai_client=genai_client,
        prompt=prompt,
        schema_cls=_JDExtractionResponse,
        primary_model=model,
    )

    requirements: list[JDRequirement] = []
    for idx, item in enumerate(extracted.requirements[:15], start=1):
        strict_weight = CATEGORY_WEIGHTS[item.category]
        requirements.append(
            JDRequirement(
                id=f"req-{idx}",
                skill=item.skill.strip(),
                category=item.category,
                weight=strict_weight,
                description=item.description.strip(),
            )
        )

    return requirements

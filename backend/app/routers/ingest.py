from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select

from ..config import get_settings
from ..database import get_session
from ..deps import get_current_user, require_project_owner
from ..ingest_service import validate_ingest_url
from ..jobs import create_job, enqueue_ingest_url_job, find_recent_active_job
from ..models import Job, Project
from ..schemas import IngestUrlRequest, JobResponse

router = APIRouter(prefix="/api/v1/ingest", tags=["ingest"])


def _to_job_response(job: Job) -> JobResponse:
    return JobResponse(
        id=job.id,
        project_id=job.project_id,
        kind=job.kind,
        status=job.status,
        progress=job.progress,
        output_path=job.output_path,
        error=job.error,
    )


def _url_ingest_enabled() -> bool:
    return get_settings().url_ingest_enabled


@router.get("/config")
def ingest_config() -> dict[str, bool]:
    """Tell the UI whether to offer "Add from URL"."""
    return {"url_ingest_enabled": _url_ingest_enabled()}


@router.post("/url", response_model=JobResponse)
def ingest_url(
    payload: IngestUrlRequest,
    project_id: str,
    session: Session = Depends(get_session),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> JobResponse:
    if not _url_ingest_enabled():
        raise HTTPException(
            status_code=403, detail="Adding videos from a link is turned off on this server."
        )
    require_project_owner(session, project_id, current_user)

    try:
        normalized_url = validate_ingest_url(payload.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    active = find_recent_active_job(
        session, project_id, kind="ingest_url", within_seconds=0
    )
    if active:
        return _to_job_response(active)

    job = create_job(session, project_id, kind="ingest_url")
    enqueue_ingest_url_job(job.id, normalized_url)
    return _to_job_response(job)

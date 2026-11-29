import os

os.environ.setdefault("DATABASE_URL", "sqlite:////tmp/prompt_video_editor_test.db")

from fastapi.testclient import TestClient

from app.main import app
from app.routers import ingest as ingest_router


def _create_project(client: TestClient) -> str:
    response = client.post(
        "/api/v1/projects",
        json={"name": "Ingest Route Test", "fps": 30, "width": 1080, "height": 1920},
    )
    assert response.status_code == 200
    return response.json()["id"]


def test_ingest_config_reports_enabled_by_default() -> None:
    client = TestClient(app)
    response = client.get("/api/v1/ingest/config")
    assert response.status_code == 200
    assert response.json() == {"url_ingest_enabled": True}


def test_ingest_url_is_refused_when_disabled(monkeypatch) -> None:
    monkeypatch.setattr(ingest_router, "_url_ingest_enabled", lambda: False)
    enqueued: list[str] = []
    monkeypatch.setattr(
        ingest_router, "enqueue_ingest_url_job", lambda job_id, url: enqueued.append(url)
    )
    client = TestClient(app)
    project_id = _create_project(client)

    assert client.get("/api/v1/ingest/config").json() == {"url_ingest_enabled": False}
    response = client.post(
        f"/api/v1/ingest/url?project_id={project_id}",
        json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"},
    )
    assert response.status_code == 403
    assert enqueued == []

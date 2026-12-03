
import pytest

from fastapi.testclient import TestClient

from app.database import (
    SessionLocal,
    MemoryRecord,
    create_database_tables,
)
from app.main import app


client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_memories():
    """Keep memory API tests independent."""

    create_database_tables()

    with SessionLocal() as db:
        db.query(MemoryRecord).delete()
        db.commit()

    yield

    with SessionLocal() as db:
        db.query(MemoryRecord).delete()
        db.commit()


def test_create_memory():
    response = client.post(
        "/memories",
        json={
            "user_id": "user-001",
            "memory_key": "project",
            "memory_value": "Agentic AI Course",
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["user_id"] == "user-001"
    assert data["memory_key"] == "project"
    assert data["memory_value"] == "Agentic AI Course"


def test_get_memory():
    client.post(
        "/memories",
        json={
            "user_id": "user-001",
            "memory_key": "language",
            "memory_value": "Python",
        },
    )

    response = client.get(
        "/memories/language",
        params={"user_id": "user-001"},
    )

    assert response.status_code == 200
    assert response.json()["memory_value"] == "Python"


def test_update_memory():
    client.post(
        "/memories",
        json={
            "user_id": "user-001",
            "memory_key": "language",
            "memory_value": "Python",
        },
    )

    response = client.put(
        "/memories/language",
        json={
            "user_id": "user-001",
            "memory_value": "Python and Java",
        },
    )

    assert response.status_code == 200
    assert response.json()["memory_value"] == "Python and Java"


def test_delete_memory():
    client.post(
        "/memories",
        json={
            "user_id": "user-001",
            "memory_key": "framework",
            "memory_value": "LangGraph",
        },
    )

    response = client.delete(
        "/memories/framework",
        params={"user_id": "user-001"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "deleted"

    get_response = client.get(
        "/memories/framework",
        params={"user_id": "user-001"},
    )

    assert get_response.status_code == 404


def test_duplicate_memory_returns_conflict():
    payload = {
        "user_id": "user-001",
        "memory_key": "project",
        "memory_value": "Agentic AI Course",
    }

    first_response = client.post("/memories", json=payload)
    second_response = client.post("/memories", json=payload)

    assert first_response.status_code == 201
    assert second_response.status_code == 409


def test_missing_memory_returns_404():
    response = client.get(
        "/memories/unknown",
        params={"user_id": "user-001"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Memory not found"


def test_memory_user_isolation():
    client.post(
        "/memories",
        json={
            "user_id": "user-001",
            "memory_key": "project",
            "memory_value": "Project A",
        },
    )

    response = client.get(
        "/memories/project",
        params={"user_id": "user-002"},
    )

    assert response.status_code == 404

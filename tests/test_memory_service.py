
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.services import memory_service


@pytest.fixture
def test_db(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    TestingSessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
    )

    Base.metadata.create_all(bind=engine)

    monkeypatch.setattr(
        memory_service,
        "SessionLocal",
        TestingSessionLocal,
    )

    yield

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def test_save_and_get_memory(test_db):
    memory_service.save_memory(
        "user-001",
        "project",
        "Agentic AI Course",
    )

    result = memory_service.get_memory(
        "user-001",
        "project",
    )

    assert result is not None
    assert result["memory_value"] == "Agentic AI Course"


def test_duplicate_memory_is_rejected(test_db):
    memory_service.save_memory(
        "user-001",
        "project",
        "Agentic AI Course",
    )

    with pytest.raises(ValueError):
        memory_service.save_memory(
            "user-001",
            "project",
            "Another Project",
        )


def test_update_memory(test_db):
    memory_service.save_memory(
        "user-001",
        "language",
        "Python",
    )

    result = memory_service.update_memory(
        "user-001",
        "language",
        "Python and Java",
    )

    assert result is not None
    assert result["memory_value"] == "Python and Java"


def test_update_nonexistent_memory(test_db):
    result = memory_service.update_memory(
        "user-001",
        "unknown",
        "Some value",
    )

    assert result is None


def test_delete_memory(test_db):
    memory_service.save_memory(
        "user-001",
        "framework",
        "LangGraph",
    )

    result = memory_service.delete_memory(
        "user-001",
        "framework",
    )

    assert result is True

    assert memory_service.get_memory(
        "user-001",
        "framework",
    ) is None


def test_memory_user_isolation(test_db):
    memory_service.save_memory(
        "user-001",
        "project",
        "Project A",
    )

    result = memory_service.get_memory(
        "user-002",
        "project",
    )

    assert result is None

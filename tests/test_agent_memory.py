
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from app.database import Base
from app.services import memory_service
from app.agents import graph as agent_graph


@pytest.fixture
def memory_test_db(monkeypatch):
    """Create an isolated SQLite database for memory tests."""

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


class FakeChatModel:
    """Mock Ollama model and capture messages sent by the agent."""

    def __init__(self):
        self.received_messages = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.received_messages.append(messages)

        return AIMessage(
            content="Mock assistant response"
        )


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeChatModel()

    monkeypatch.setattr(
        agent_graph,
        "ChatOllama",
        lambda **kwargs: model,
    )

    return model


def invoke_agent(user_id, thread_id):
    graph = agent_graph.build_agent(
        checkpointer=MemorySaver()
    )

    return graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="What project am I working on?"
                )
            ]
        },
        config={
            "configurable": {
                "thread_id": thread_id,
                "user_id": user_id,
            }
        },
    )


def test_agent_receives_saved_memory(
    memory_test_db,
    fake_model,
):
    memory_service.save_memory(
        "user-001",
        "project",
        "Agentic AI Course",
    )

    invoke_agent(
        "user-001",
        "thread-101",
    )

    system_message = fake_model.received_messages[0][0]

    assert "Agentic AI Course" in system_message["content"]


def test_memory_is_available_across_threads(
    memory_test_db,
    fake_model,
):
    memory_service.save_memory(
        "user-001",
        "project",
        "Agentic AI Course",
    )

    invoke_agent(
        "user-001",
        "thread-101",
    )

    invoke_agent(
        "user-001",
        "thread-202",
    )

    second_system_message = (
        fake_model.received_messages[1][0]
    )

    assert (
        "Agentic AI Course"
        in second_system_message["content"]
    )


def test_user_memory_isolation(
    memory_test_db,
    fake_model,
):
    memory_service.save_memory(
        "user-001",
        "project",
        "Project A",
    )

    invoke_agent(
        "user-002",
        "thread-303",
    )

    system_message = fake_model.received_messages[0][0]

    assert "No saved long-term memories." in system_message["content"]
    assert "Project A" not in system_message["content"]


def test_agent_receives_empty_memory_context(
    memory_test_db,
    fake_model,
):
    invoke_agent(
        "user-003",
        "thread-404",
    )

    system_message = fake_model.received_messages[0][0]

    assert (
        "No saved long-term memories."
        in system_message["content"]
    )

from fastapi import FastAPI, HTTPException, status
from app.models import TaskCreate, TaskUpdate, TaskResponse, TaskSuggestionRequest, TaskExplanationRequest
from app.llm import(
    LLMNotconfigured,
    LLMProviderError,
    TaskExplanation,
    Tasksuggestion,
    explain_task,
    suggest_task,
) 
import json
import ollama
from app.tools.task_tools import TASK_TOOLS
import os
from app.models import AssistantRequest
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from contextlib import asynccontextmanager
from app.agents.graph import build_agent
from langgraph.types import Command
from app.models import AssistantResumeRequest
from app.database import (SessionLocal, create_database_tables, TaskRecord,)
from app.models import MemoryCreate, MemoryUpdate, MemoryResponse
from app.services.memory_service import (
    save_memory,
    get_memory,
    update_memory,
    delete_memory,
)

@asynccontextmanager
async def lifespan(app: FastAPI):
     # Create the task database tables if they don't exist.
    create_database_tables()

    # Initialize persistent LangGraph conversation memory.
    with SqliteSaver.from_conn_string(
        "agent_memory.db"
    ) as checkpointer:
        app.state.agent_graph = build_agent(checkpointer)
        yield

"""Important: agent_memory.db is created locally. The connection stays open while FastAPI is running and is closed during application shutdown.
This is a local learning setup; production deployments need appropriate database lifecycle and concurrency management."""

app = FastAPI(
    title="Azure Agentic AI",
    description="My hands-on AI engineering learning project",
    version="0.1.0",
    lifespan=lifespan,
)

# Temporary in-memory storage for this lesson.
#tasks: dict[int, TaskResponse] = {}
#next_task_id = 1

@app.get("/")
def root():
    return {
        "message": "Welcome my Azure Agentic AI project!",
        "lesson": 1,
        "status": "running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "azure-agentic-ai",
    }

@app.post("/tasks", response_model=TaskResponse, status_code= status.HTTP_201_CREATED)
def create_task(task: TaskCreate) -> TaskResponse:
    """Save a new task in the SQLite database."""

    with SessionLocal() as db:
        db_task = TaskRecord(
            title=task.title,
            description=task.description,
            priority=task.priority,
            completed=False,
        )

        db.add(db_task)
        db.commit()
        db.refresh(db_task)

        return TaskResponse(
            id=db_task.id,
            title=db_task.title,
            description=db_task.description,
            priority=db_task.priority,
            completed=db_task.completed,
        )


@app.get("/tasks", response_model=list[TaskResponse])
def list_tasks() -> list[TaskResponse]:
    """Retrieve all tasks from SQLite."""

    with SessionLocal() as db:
        db_tasks = (
            db.query(TaskRecord)
            .order_by(TaskRecord.id)
            .all()
        )

        return [
            TaskResponse(
                id=task.id,
                title=task.title,
                description=task.description,
                priority=task.priority,
                completed=task.completed,
            )
            for task in db_tasks
        ]


@app.get("/tasks/{task_id}", response_model=TaskResponse)
def get_task(task_id: int) -> TaskResponse:
    """Retrieve one task by its ID."""

    with SessionLocal() as db:
        task = db.get(TaskRecord, task_id)

        if task is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Task {task_id} not found",
            )

        return TaskResponse(
            id=task.id,
            title=task.title,
            description=task.description,
            priority=task.priority,
            completed=task.completed,
        )


@app.patch("/tasks/{task_id}/complete", response_model=TaskResponse)
def complete_task(task_id: int) -> TaskResponse:
    """Mark an existing task as completed."""

    with SessionLocal() as db:
        task = db.get(TaskRecord, task_id)

        if task is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Task {task_id} not found",
            )

        task.completed = True

        db.commit()
        db.refresh(task)

        return TaskResponse(
            id=task.id,
            title=task.title,
            description=task.description,
            priority=task.priority,
            completed=task.completed,
        )


@app.post("/tasks/suggest", response_model=Tasksuggestion)
def suggest_task_endpoint(body : TaskSuggestionRequest) -> Tasksuggestion:
    try:
        return suggest_task(body.request)

    except LLMNotconfigured as exc:
        raise HTTPException(status_code = 503, detail="AI service not configured") from exc

    except LLMProviderError as exc:
        detail = "AI service could not generate a task suggestion"
        cause = exc.__cause__
        if cause is not None:
            detail = f"{detail}. {type(cause).__name__}: {cause}"
        raise HTTPException(status_code=502, detail=detail) from exc


@app.post("/tasks/explain", response_model=TaskExplanation)
def explain_task_endpoint(body: TaskExplanationRequest) -> TaskExplanation:
    try:
        return explain_task(body.request)

    except LLMNotconfigured as exc:
        raise HTTPException(status_code=503, detail="AI service not configured") from exc

    except LLMProviderError as exc:
        detail = "AI service could not explain the task"
        cause = exc.__cause__
        if cause is not None:
            detail = f"{detail}. {type(cause).__name__}: {cause}"
        raise HTTPException(status_code=502, detail=detail) from exc


def execute_tool(tool_name: str, arguments: dict):
    """
    Execute only explicitly registered application tools.
    Never execute arbitrary Python code from the LLM.
    """

    if tool_name == "create_task":
        task = TaskCreate.model_validate(arguments)
        return create_task(task).model_dump()

    if tool_name == "list_tasks":
        return [task.model_dump() for task in list_tasks()]

    raise ValueError(f"Tool not allowed: {tool_name}")


def message_content(message):
    if hasattr(message, "content"):
        return message.content
    return message["content"]


def response_text(messages):
    """Prefer a rejected tool result over the model's later summary."""
    for message in reversed(messages):
        if getattr(message, "name", None) != "create_task":
            continue
        raw = message_content(message)
        if not isinstance(raw, str):
            break
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            break
        if payload.get("status") == "rejected":
            return payload.get("message") or "The task was rejected by the user."
        break
    return message_content(messages[-1])


def get_pending_approval(graph, thread_id: str):
    """Find an outstanding approval interrupt for a conversation."""

    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }

    snapshot = graph.get_state(config)

    for task in snapshot.tasks:
        for pending_interrupt in task.interrupts:
            approval = pending_interrupt.value

            if (
                isinstance(approval, dict)
                and approval.get("type") == "approval_required"
            ):
                return approval

    return None

@app.post("/assistant/chat")
def assistant_chat(body: AssistantRequest):
    try:
        result = app.state.agent_graph.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": body.message,
                    }
                ]
            },
            config={
                "configurable": {
                    "thread_id": body.thread_id,
                    "user_id": body.user_id,
                },
                "recursion_limit": 10,
            },
        )
        # Check whether LangGraph paused for approval.
        interrupts = result.get("__interrupt__", [])
        if interrupts:
            approval_request = interrupts[0].value
            return {
                "status": "approval_required",
                "thread_id": body.thread_id,
                "approval": approval_request,
                "workflow" : "langgraph",
            }

        messages = result["messages"]
        content = response_text(messages)

        return {
            "status": "completed",
            "response": content,
            "messages_count": len(messages),
            "thread_id": body.thread_id,
            "workflow" : "langgraph",
        }

    except Exception as exc:
        raise HTTPException(
            status_code = 502,
            detail = "The LangGraph agent could not process the request"
        ) from exc



@app.post("/assistant/resume")
def assistant_resume(body: AssistantResumeRequest):
    try:
        # Do not resume a conversation without a pending approval.
        approval = get_pending_approval(
            app.state.agent_graph,
            body.thread_id,
        )

        if approval is None:
            raise HTTPException(
                status_code=409,
                detail="No pending approval exists for this conversation",
            )

        if approval.get("tool") not in {
            "create_task",
            "update_task",
        }:
            raise HTTPException(
                status_code=400,
                detail="Unsupported tool for approval",
            )

        result = app.state.agent_graph.invoke(
            Command(
                resume={
                    "approved": body.approved,
                }
            ),
            config={
                "configurable": {
                    "thread_id": body.thread_id,
                    "user_id": body.user_id,
                },
                "recursion_limit": 10,
            },
        )

        interrupts = result.get("__interrupt__", [])

        if interrupts:
            return {
                "status": "approval_required",
                "thread_id": body.thread_id,
                "approval": interrupts[0].value,
            }

        messages = result["messages"]
        final_message = messages[-1]

        content = (
            final_message.content
            if hasattr(final_message, "content")
            else final_message["content"]
        )

        return {
            "status": "completed",
            "decision": "approved" if body.approved else "rejected",
            "response": content,
            "thread_id": body.thread_id,
            "workflow": "langgraph",
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="The LangGraph workflow could not be resumed",
        ) from exc



@app.get("/assistant/approval/{thread_id}")
def get_approval_status(thread_id: str):
    try:
        approval = get_pending_approval(
            app.state.agent_graph,
            thread_id,
        )

        if approval is None:
            return {
                "status": "no_pending_approval",
                "thread_id": thread_id,
                "approval": None,
            }

        return {
            "status": "approval_required",
            "thread_id": thread_id,
            "approval": approval,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="Could not retrieve approval status",
        ) from exc


@app.patch("/tasks/{task_id}", response_model=TaskResponse)
def update_task(task_id: int, update: TaskUpdate) -> TaskResponse:
    """Update selected fields of an existing task."""

    changes = update.model_dump(exclude_unset=True)

    if not changes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one field must be provided",
        )

    with SessionLocal() as db:
        task = db.get(TaskRecord, task_id)

        if task is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Task {task_id} not found",
            )

        for field, value in changes.items():
            setattr(task, field, value)

        db.commit()
        db.refresh(task)

        return TaskResponse(
            id=task.id,
            title=task.title,
            description=task.description,
            priority=task.priority,
            completed=task.completed,
        )
@app.post("/memories", response_model=MemoryResponse, status_code=201)
def create_memory_endpoint(body: MemoryCreate) -> MemoryResponse:
    try:
        result = save_memory(
            body.user_id,
            body.memory_key,
            body.memory_value,
        )
        return MemoryResponse.model_validate(result)

    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc


@app.get("/memories/{memory_key}", response_model=MemoryResponse)
def get_memory_endpoint(
    memory_key: str,
    user_id: str,
) -> MemoryResponse:

    result = get_memory(user_id, memory_key)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Memory not found",
        )

    return MemoryResponse.model_validate(result)


@app.put("/memories/{memory_key}", response_model=MemoryResponse)
def update_memory_endpoint(
    memory_key: str,
    body: MemoryUpdate,
) -> MemoryResponse:

    result = update_memory(
        body.user_id,
        memory_key,
        body.memory_value,
    )

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Memory not found",
        )

    return MemoryResponse.model_validate(result)


@app.delete("/memories/{memory_key}")
def delete_memory_endpoint(
    memory_key: str,
    user_id: str,
):
    deleted = delete_memory(user_id, memory_key)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Memory not found",
        )

    return {
        "status": "deleted",
        "memory_key": memory_key,
    }
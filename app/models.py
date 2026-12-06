from typing import Literal
from pydantic import BaseModel, Field

class TaskCreate(BaseModel):
    title: str = Field(
        min_length=3,
        max_length=100,
        description="A short description of the task",
    )
    description: str = Field(
        default='',
        max_length=500,
        description="Optional task details",
    )
    priority: Literal["low", "medium", "high"] = "medium"


class TaskUpdate(BaseModel):
    title: str | None = Field(
        default=None,
        min_length=3,
        max_length=100,
    )

    description: str | None = Field(
        default=None,
        max_length=500,
    )

    priority: Literal["low", "medium", "high"] | None = None


class TaskResponse(BaseModel):
    id: int
    title: str
    description: str
    priority: Literal["low", "medium", "high"]
    completed:bool = False

class TaskSuggestionRequest(BaseModel):
    request: str = Field(
        min_length=3,
        max_length=500,
        description="Describe the task you want the AI to suggest.",
    )
class TaskExplanationRequest(BaseModel):
    request: str = Field(
        min_length=3,
        max_length=500,
        description="Explain the task you want the AI to explain.",
    )

class AssistantRequest(BaseModel):
    message: str = Field(
        min_length=3,
        max_length=2000,
    )

    thread_id: str = Field(
        default="default",
        min_length=3,
        max_length=100,
        description="Identifies a conversation thread.",
    )

    user_id: str = Field(
        default="user-001",
        min_length=1,
        max_length=100,
        description="Identifies the user whose longterm memories are available.",
    )


class AssistantResumeRequest(BaseModel):
    thread_id : str = Field(
        min_length=1,
        max_length=100,
    )
    approved: bool

    user_id : str = Field(
        default= "user-001",
        min_length=1,
        max_length=100,
    )


class MemoryCreate(BaseModel):
    user_id: str = Field(min_length=1, max_length=100)
    memory_key: str = Field(min_length=1, max_length=100)
    memory_value: str = Field(min_length=1, max_length=5000)


class MemoryUpdate(BaseModel):
    user_id: str = Field(min_length=1, max_length=100)
    memory_value: str = Field(min_length=1, max_length=5000)


class MemoryResponse(BaseModel):
    id: int
    user_id: str
    memory_key: str
    memory_value: str


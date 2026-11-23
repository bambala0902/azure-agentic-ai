from langchain_core.tools import tool
from langgraph.types import interrupt
from app.models import TaskCreate, TaskUpdate

@tool
def create_task(
    title: str,
    description :str,
    priority : str,
) -> dict:
    """Create a task after receiving human approval."""

    # Pause the graph before performing the task creation.
    approval = interrupt(
        {
            "type": "approval_required",
            "tool": "create_task",
            "message": "The assistant wants to create this task.",
            "arguments":{
                "title": title,
                "description": description,
                "priority": priority,
            },
        },
    )

    # Resume here after the user makes a decision.
    if not approval.get("approved", False):
        return{
            "status": "rejected",
            "message": "The task was rejected by the user.",
            "title": None,
        }

    from app.main import create_task as save_task
    task = TaskCreate(title=title, description=description, priority=priority)
    result = save_task(task)
    return result.model_dump()

@tool
def list_tasks() -> list[dict]:
    """ Retrieve all existing tasks."""
    from app.main import list_tasks as get_tasks
    return [task.model_dump() for task in get_tasks()]

@tool
def update_task(
    task_id: int,
    title: str = None,
    description: str = None,
    priority: str = None,
) -> dict:
    """Update an existing task after receiving human approval."""

    from app.database import SessionLocal, TaskRecord
    # Step 1: Validate the tasks exists.
    with SessionLocal() as db:
        existing_task = db.get(TaskRecord, task_id)

        if existing_task is None:
            return{
                "status": "error",
                "message": f"Task with ID {task_id} not found.",
            }
    # Step 2: Collect fields to update.
    changes = {
        key: value
        for key, value in {
            "title": title,
            "description": description,
            "priority": priority,
        }.items()
        if value is not None
    }
    if not changes:
        return{
            "status": "error",
            "message": "At leaset one field must be provided.",
        }
    # Step 3: Request human approval
    approval = interrupt(
        {
            "type": "approval_required",
            "tool": "update_task",
            "message": "The assistant wants to update an existing task.",
            "arguments":{
                "task_id": task_id,
                "changes": changes,
            },
        },
    )
    # Step 4: Handle rejection
    if not approval.get("approved", False):
        return{
            "status": "rejected",
            "message": "The user rejected the task update.",
            "task_id": task_id,
        }
    # Step 5: Update database only after approval
    from app.main import update_task as save_update

    task_update = TaskUpdate(**changes)

    result = save_update(task_id, task_update)

    return {
        "status": "updated",
        "task": result.model_dump(),
    }

TASK_TOOLS = [create_task, list_tasks, update_task]

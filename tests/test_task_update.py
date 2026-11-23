
from fastapi.testclient import TestClient

from app.main import app


def test_update_task_priority():
    with TestClient(app) as client:
        created = client.post(
            "/tasks",
            json={
                "title": "Learn Python",
                "description": "Practice daily",
                "priority": "low",
            },
        )

        task_id = created.json()["id"]

        response = client.patch(
            f"/tasks/{task_id}",
            json={"priority": "high"},
        )

        assert response.status_code == 200
        assert response.json()["priority"] == "high"
        assert response.json()["title"] == "Learn Python"


def test_update_task_not_found():
    with TestClient(app) as client:
        response = client.patch(
            "/tasks/999999",
            json={"priority": "high"},
        )

        assert response.status_code == 404


def test_update_task_empty_request():
    with TestClient(app) as client:
        created = client.post(
            "/tasks",
            json={"title": "Test task"},
        )

        response = client.patch(
            f"/tasks/{created.json()['id']}",
            json={},
        )

        assert response.status_code == 400
        
def test_update_task_tool_requires_approval():
    from unittest.mock import patch

    from app.agents.task_tools import update_task

    with patch(
        "app.agents.task_tools.interrupt",
        return_value={"approved": False},
    ) as mock_interrupt:
        result = update_task.invoke({
            "task_id": 1,
            "priority": "high",
        })

    approval = mock_interrupt.call_args.args[0]
    assert approval["type"] == "approval_required"
    assert approval["tool"] == "update_task"
    assert approval["arguments"]["task_id"] == 1
    assert approval["arguments"]["changes"] == {"priority": "high"}
    assert result["status"] == "rejected"
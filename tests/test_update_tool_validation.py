from unittest.mock import patch

from app.agents.task_tools import update_task


@patch("app.database.SessionLocal")
def test_update_nonexistent_task_does_not_request_approval(mock_session):
    mock_db = mock_session.return_value.__enter__.return_value
    mock_db.get.return_value = None

    result = update_task.invoke({
        "task_id": 999,
        "priority": "high",
    })

    assert result["status"] == "error"
    assert "not found" in result["message"].lower()
    mock_db.get.assert_called_once() 
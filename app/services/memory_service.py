
from sqlalchemy.exc import IntegrityError

from app.database import MemoryRecord, SessionLocal


def _memory_to_dict(memory: MemoryRecord) -> dict:
    """Convert a database memory record into a dictionary."""

    return {
        "id": memory.id,
        "user_id": memory.user_id,
        "memory_key": memory.memory_key,
        "memory_value": memory.memory_value,
        "created_at": memory.created_at,
        "updated_at": memory.updated_at,
    }


def save_memory(
    user_id: str,
    memory_key: str,
    memory_value: str,
) -> dict:
    """Save a new long-term memory."""

    if not user_id.strip():
        raise ValueError("User ID cannot be empty.")

    if not memory_key.strip():
        raise ValueError("Memory key cannot be empty.")

    if not memory_value.strip():
        raise ValueError("Memory value cannot be empty.")

    with SessionLocal() as db:
        memory = MemoryRecord(
            user_id=user_id.strip(),
            memory_key=memory_key.strip(),
            memory_value=memory_value.strip(),
        )

        db.add(memory)

        try:
            db.commit()
            db.refresh(memory)
        except IntegrityError as exc:
            db.rollback()
            raise ValueError(
                "Memory already exists for this user and key."
            ) from exc

        return _memory_to_dict(memory)


def get_memory(
    user_id: str,
    memory_key: str,
) -> dict | None:
    """Retrieve a memory belonging to a specific user."""

    with SessionLocal() as db:
        memory = (
            db.query(MemoryRecord)
            .filter(
                MemoryRecord.user_id == user_id,
                MemoryRecord.memory_key == memory_key,
            )
            .first()
        )

        if memory is None:
            return None

        return _memory_to_dict(memory)


def update_memory(
    user_id: str,
    memory_key: str,
    memory_value: str,
) -> dict | None:
    """Update an existing memory."""

    if not memory_value.strip():
        raise ValueError("Memory value cannot be empty.")

    with SessionLocal() as db:
        memory = (
            db.query(MemoryRecord)
            .filter(
                MemoryRecord.user_id == user_id,
                MemoryRecord.memory_key == memory_key,
            )
            .first()
        )

        if memory is None:
            return None

        memory.memory_value = memory_value.strip()

        db.commit()
        db.refresh(memory)

        return _memory_to_dict(memory)


def delete_memory(
    user_id: str,
    memory_key: str,
) -> bool:
    """Delete a memory belonging to a specific user."""

    with SessionLocal() as db:
        memory = (
            db.query(MemoryRecord)
            .filter(
                MemoryRecord.user_id == user_id,
                MemoryRecord.memory_key == memory_key,
            )
            .first()
        )

        if memory is None:
            return False

        db.delete(memory)
        db.commit()

        return True

def get_user_memories(user_id: str) -> list[dict]:
    "Retrieve all long-term memories belonging to a specific user."
    with SessionLocal() as db:
        memories = (
            db.query(MemoryRecord)
            .filter(MemoryRecord.user_id == user_id)
            .order_by(MemoryRecord.id)
            .all()
        )
        return [
            _memory_to_dict(memory) for memory in memories
        ]


"""Monotonic application IDs with explicit checkpointable state."""


class IdGenerator:
    def __init__(self) -> None:
        self._next_id = 0

    def next(self) -> int:
        value = self._next_id
        self._next_id += 1
        return value

    def peek_next_id(self) -> int:
        """Return the next ID without consuming it (for checkpointing)."""
        return self._next_id

    def restore_next_id(self, value: int) -> None:
        """Restore the next ID from a trusted checkpoint."""
        if type(value) is not int or value < 0:
            raise ValueError("next ID must be a nonnegative integer")
        self._next_id = value


id_generator = IdGenerator()

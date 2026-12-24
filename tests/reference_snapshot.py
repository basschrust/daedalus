"""Process-local, immutable reference results for integration tests."""

import pickle
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class ReferenceSnapshot(Generic[T]):
    payload: bytes

    @classmethod
    def capture(cls, *, result: T) -> "ReferenceSnapshot[T]":
        return cls(payload=pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))

    def restore(self) -> T:
        # Only deserialize results created by this test process.
        # Every consumer receives its own value, not shared mutable state.
        return pickle.loads(self.payload)

"""One coordinator-owned immutable public frame, borrowed at the decision barrier."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from struct import Struct


@dataclass(frozen=True, slots=True)
class SharedPublicFrame:
    name: str
    day: int
    tick: int
    size: int


class SharedPublicFrameWriter:
    """Reuse a single allocation; never overwrite a published, in-flight frame.

    Only the coordinator unlinks segments, after the last barrier or after
    stopping all workers. A worker may retain an idle mapping until its next
    request; this is safe on POSIX and on Windows (where unlink is a no-op).
    """

    HEADER = Struct("!8sqqQ")
    MAGIC = b"DAEDPUB1"
    MIN_CAPACITY = 65536

    def __init__(self) -> None:
        self._segment: SharedMemory | None = None
        self._in_flight: SharedPublicFrame | None = None
        self._closed = False

    @property
    def capacity(self) -> int:
        return self._segment.size if self._segment is not None else 0

    @staticmethod
    def _release(*, segment: SharedMemory) -> None:
        try:
            segment.unlink()
        finally:
            segment.close()

    def publish(self, *, payload: bytes, day: int, tick: int) -> SharedPublicFrame:
        if self._closed or self._in_flight is not None:
            raise RuntimeError("Shared public frame slot is not available")
        if not payload:
            raise ValueError("Empty public frame")
        required = self.HEADER.size + len(payload)
        if self.capacity < required:
            replacement = SharedMemory(
                create=True, size=max(self.MIN_CAPACITY, 1 << (required - 1).bit_length())
            )
            previous, self._segment = self._segment, replacement
            if previous is not None:
                self._release(segment=previous)
        segment = self._segment
        assert segment is not None
        segment.buf[self.HEADER.size : required] = payload
        self.HEADER.pack_into(segment.buf, 0, self.MAGIC, day, tick, len(payload))
        frame = SharedPublicFrame(name=segment.name, day=day, tick=tick, size=len(payload))
        self._in_flight = frame
        return frame

    def complete(self, *, frame: SharedPublicFrame) -> None:
        if self._in_flight is None or self._in_flight != frame:
            raise ValueError("Invalid shared public frame completion")
        self._in_flight = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        segment, self._segment = self._segment, None
        self._in_flight = None
        if segment is not None:
            self._release(segment=segment)


class SharedPublicFrameReader:
    """Cache an attachment, but lend only read-only, scoped buffer views."""

    def __init__(self) -> None:
        self._segment: SharedMemory | None = None

    @contextmanager
    def read(self, *, frame: SharedPublicFrame, day: int, tick: int) -> Iterator[memoryview]:
        if (frame.day, frame.tick) != (day, tick) or type(frame.size) is not int or frame.size <= 0:
            raise ValueError("Invalid shared public frame clock or size")
        if self._segment is None or self._segment.name != frame.name:
            self.close()
            self._segment = SharedMemory(name=frame.name, create=False)
        segment = self._segment
        header = SharedPublicFrameWriter.HEADER
        end = header.size + frame.size
        if end > segment.size or header.unpack_from(segment.buf) != (
            SharedPublicFrameWriter.MAGIC,
            day,
            tick,
            frame.size,
        ):
            raise ValueError("Invalid shared public frame header or bounds")
        # No view survives decoding. The reconstructed market observations
        # are ordinary immutable Python values, not shared writable objects.
        with segment.buf[header.size : end] as span, span.toreadonly() as readonly:
            yield readonly

    def close(self) -> None:
        segment, self._segment = self._segment, None
        if segment is not None:
            segment.close()

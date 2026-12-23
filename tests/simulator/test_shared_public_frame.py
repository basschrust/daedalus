"""Shared-memory ownership, barrier safety and lossless observation decoding."""

from dataclasses import replace
from multiprocessing import get_context
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from multiprocessing.shared_memory import SharedMemory
from pickle import dumps

import pytest

from marketsim.simulator.decision_backend import AgentDecisionBackendFactory
from marketsim.simulator.decision_executor import ProcessDecisionBackend
from marketsim.simulator.shared_public_frame import (
    SharedPublicFrame,
    SharedPublicFrameReader,
    SharedPublicFrameWriter,
)


def test_frame_reuse_growth_and_readonly_borrow() -> None:
    writer, reader = SharedPublicFrameWriter(), SharedPublicFrameReader()
    try:
        first = writer.publish(payload=b"first", day=0, tick=0)
        capacity = writer.capacity
        with reader.read(frame=first, day=0, tick=0) as borrowed:
            assert borrowed.readonly
            assert bytes(borrowed) == b"first"
            with pytest.raises(TypeError):
                borrowed[0] = 0
            with pytest.raises(RuntimeError, match="slot is not available"):
                writer.publish(payload=b"early", day=0, tick=1)
        with pytest.raises(ValueError):
            bytes(borrowed)
        with pytest.raises(ValueError, match="completion"):
            writer.complete(frame=replace(first, tick=1))
        writer.complete(frame=first)
        second = writer.publish(payload=b"next", day=0, tick=1)
        assert second.name == first.name
        assert writer.capacity == capacity
        with pytest.raises(ValueError, match="header"):
            with reader.read(frame=first, day=0, tick=0):
                pass
        with reader.read(frame=second, day=0, tick=1) as borrowed:
            assert bytes(borrowed) == b"next"
        writer.complete(frame=second)
        large = b"x" * (capacity + 1)
        grown = writer.publish(payload=large, day=1, tick=0)
        assert grown.name != second.name
        assert writer.capacity >= len(large) + writer.HEADER.size
        with reader.read(frame=grown, day=1, tick=0) as borrowed:
            assert borrowed == large
        writer.complete(frame=grown)
        # Both POSIX unlink and the Windows last-handle rule must retire
        # the previous segment after the reader switches to the new one.
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=first.name)
    finally:
        reader.close()
        writer.close()
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=grown.name)
    assert writer.capacity == 0
    writer.close()
    reader.close()


def test_invalid_descriptor_and_exception_release() -> None:
    writer, reader = SharedPublicFrameWriter(), SharedPublicFrameReader()
    try:
        frame = writer.publish(payload=dumps({"data": 1}), day=2, tick=3)
        for invalid in (
            replace(frame, day=1),
            replace(frame, tick=4),
            replace(frame, size=0),
            replace(frame, size=frame.size + 1),
            replace(frame, size=writer.capacity + 1),
        ):
            with pytest.raises(ValueError, match="shared public frame"):
                with reader.read(frame=invalid, day=2, tick=3):
                    pytest.fail("Invalid descriptor was accepted")
        with pytest.raises(RuntimeError, match="decode failure"):
            with reader.read(frame=frame, day=2, tick=3):
                raise RuntimeError("decode failure")
        # No lingering exported buffer after an exception.
        reader.close()
        writer.complete(frame=frame)
    finally:
        reader.close()
        writer.close()


@pytest.mark.parametrize(
    ("setting", "requested", "participants", "expected"),
    [
        ("auto", 1, 5, "pipe"),
        ("auto", 8, 1, "pipe"),
        ("auto", 8, 2, "shared"),
        ("pipe", 4, 5, "pipe"),
        ("shared", 1, 5, "shared"),
    ],
)
def test_transport_selection(
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    requested: int,
    participants: int,
    expected: str,
) -> None:
    monkeypatch.setenv("DAEDALUS_AGENT_BACKEND", "process")
    monkeypatch.setenv("DAEDALUS_AGENT_WORKERS", str(requested))
    monkeypatch.setenv(ProcessDecisionBackend.PUBLIC_TRANSPORT_ENV, setting)
    backend = AgentDecisionBackendFactory.create(participant_count=participants)
    try:
        assert isinstance(backend, ProcessDecisionBackend)
        assert backend.public_transport == expected
        monkeypatch.setenv(ProcessDecisionBackend.PUBLIC_TRANSPORT_ENV, "invalid")
        assert backend.public_transport == expected
    finally:
        backend.close()


def test_invalid_transport_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ProcessDecisionBackend.PUBLIC_TRANSPORT_ENV, "invalid")
    with pytest.raises(ValueError, match=ProcessDecisionBackend.PUBLIC_TRANSPORT_ENV):
        ProcessDecisionBackend(workers=2)


class SpawnedReader:
    STARTUP_TIMEOUT = 60
    FRAME_TIMEOUT = 15
    READY = b"ready"

    @staticmethod
    def serve(*, connection: Connection) -> None:
        reader = SharedPublicFrameReader()
        try:
            # Spawn imports the application before entering serve(). Keep
            # that startup cost separate from the shared-memory round trip.
            connection.send_bytes(SpawnedReader.READY)
            while True:
                frame: SharedPublicFrame | None = connection.recv()
                if frame is None:
                    return
                with reader.read(frame=frame, day=frame.day, tick=frame.tick) as borrowed:
                    result = bytes(borrowed)
                connection.send_bytes(result)
        finally:
            reader.close()
            connection.close()

    @staticmethod
    def receive(*, connection: Connection, worker: BaseProcess, timeout: int, phase: str) -> bytes:
        ready = wait([connection, worker.sentinel], timeout=timeout)
        if connection not in ready:
            if worker.sentinel in ready:
                pytest.fail(f"{phase}: reader exited (exitcode={worker.exitcode})")
            pytest.fail(
                f"{phase}: reader did not respond within {timeout}s "
                f"(pid={worker.pid}, exitcode={worker.exitcode})"
            )
        try:
            return connection.recv_bytes()
        except EOFError:
            pytest.fail(f"{phase}: reader closed the pipe (exitcode={worker.exitcode})")


def test_spawned_reader_reattaches_on_growth_and_releases_segments() -> None:
    context = get_context("spawn")
    parent, child = context.Pipe()
    worker = context.Process(target=SpawnedReader.serve, kwargs={"connection": child})
    writer = SharedPublicFrameWriter()
    names: list[str] = []
    try:
        worker.start()
        child.close()
        assert (
            SpawnedReader.receive(
                connection=parent,
                worker=worker,
                timeout=SpawnedReader.STARTUP_TIMEOUT,
                phase="reader startup",
            )
            == SpawnedReader.READY
        )
        for tick, size in enumerate((16, 32, 80000, 50)):
            payload = bytes([tick]) * size
            frame = writer.publish(payload=payload, day=0, tick=tick)
            names.append(frame.name)
            parent.send(frame)
            assert (
                SpawnedReader.receive(
                    connection=parent,
                    worker=worker,
                    timeout=SpawnedReader.FRAME_TIMEOUT,
                    phase=f"shared frame tick={tick}, size={size}",
                )
                == payload
            )
            writer.complete(frame=frame)
        assert names[0] == names[1] != names[2] == names[3]
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=names[0])
        parent.send(None)
        worker.join(timeout=SpawnedReader.FRAME_TIMEOUT)
        assert worker.exitcode == 0, f"reader shutdown failed (exitcode={worker.exitcode})"
    finally:
        child.close()
        parent.close()
        try:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
                if worker.is_alive():
                    worker.kill()
                    worker.join(timeout=5)
            worker.close()
        finally:
            writer.close()
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=names[-1])

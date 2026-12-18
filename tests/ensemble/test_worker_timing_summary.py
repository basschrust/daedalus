"""The supervisor must not read timing files while workers own them."""

import csv
import json
from pathlib import Path

from marketsim.ensemble import runner


def test_timing_summary_reads_only_finished_workers(monkeypatch, tmp_path):
    members = []
    for i, status in enumerate(("completed", "pending", "failed"), start=1):
        directory = tmp_path / f"member_{i:06d}"
        directory.mkdir()
        (directory / "worker_timing.json").write_text(
            json.dumps({"wall_seconds": float(i)}), encoding="utf-8"
        )
        members.append(
            {"member": directory.name, "seed": i, "status": status, "run_dir": str(directory)}
        )
    original_read = Path.read_text
    reads = []

    def track_read(path, *args, **kwargs):
        if path.name == "worker_timing.json":
            reads.append(path.parent.name)
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", track_read)
    runner._write_timing_summary(tmp_path, members)
    assert reads == ["member_000001", "member_000003"]
    with (tmp_path / "timing_summary.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["worker_wall_seconds"] for row in rows] == ["1.0", "", "3.0"]

    # Once the future has been collected, the parent can safely read final timing.
    members[1]["status"] = "completed"
    reads.clear()
    runner._write_timing_summary(tmp_path, members)
    assert reads == ["member_000001", "member_000002", "member_000003"]
    with (tmp_path / "timing_summary.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["worker_wall_seconds"] for row in rows] == ["1.0", "2.0", "3.0"]


def test_final_timing_error_preserves_child_log(monkeypatch, tmp_path):
    directory = tmp_path / "member_000001"
    directory.mkdir()
    member = {"member": directory.name, "config": "example.yaml", "run_dir": str(directory)}
    original_write = runner._write_json

    def write_json(path, payload):
        if payload["finished_at"] is not None:
            raise PermissionError("simulated Windows sharing violation")
        return original_write(path, payload)

    def run_child(command, **kwargs):
        kwargs["stdout"].write("Child finished successfully\n")
        return runner.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(runner, "_write_json", write_json)
    monkeypatch.setattr(runner.subprocess, "run", run_child)
    assert runner._execute_member(root=tmp_path, member=member, python="python") == (
        member["member"],
        127,
    )
    log = (directory / "worker_console.log").read_text(encoding="utf-8")
    assert "Child finished successfully" in log
    assert "final worker timing" in log
    assert "sharing violation" in log

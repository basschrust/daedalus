"""Verify installed ensemble documentation without depending on release tooling.

The release installer is intentionally kept outside the Daedalus repository.
Runtime behavior is covered by test_runner.py and test_ensemble_var_seed.py.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_readme_documents_two_worker_and_dataset_commands():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Parallel ensembles (independent processes)" in readme
    assert (
        "python -m run.simulation_main --dataset wig20 "
        "--ensemble-size 2 --workers 2 --ensemble-seed 10001"
    ) in readme
    assert "--ensemble-size 2 --workers 1 --ensemble-seed 10001" in readme


def test_readme_documents_member_replay_and_output_isolation():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "input/ensembles/" in readme
    assert "output/ensembles/" in readme
    assert "worker_console.log" in readme
    assert "daedalus.duckdb" in readme
    assert "PYTHONHASHSEED" in readme

"""The import profiler measures each sample in its own interpreter."""

from pathlib import Path

import pytest

from tools.profile_imports import ImportProfiler


def test_import_samples_use_independent_interpreters(tmp_path: Path) -> None:
    (tmp_path / "import_sample.py").write_text(
        "from pathlib import Path\n"
        "with Path('imports.txt').open('a') as log:\n"
        "    log.write('imported\\n')\n",
        encoding="utf-8",
    )
    row = ImportProfiler.measure(root=tmp_path, module="import_sample", repetitions=2)
    assert row["module"] == "import_sample"
    assert row["median_seconds"] >= 0
    assert len(row["samples"]) == 2
    assert all(sample["imported_modules"] > 0 for sample in row["samples"])
    assert (tmp_path / "imports.txt").read_text().splitlines() == ["imported", "imported"]


def test_import_profiler_rejects_nonpositive_repetitions(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive"):
        ImportProfiler.measure(root=tmp_path, module="import_sample", repetitions=0)

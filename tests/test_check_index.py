"""Tests for the Docker build-time index compatibility guard."""

import json
import subprocess
import sys
from pathlib import Path

CHECK_SCRIPT = str(Path(__file__).resolve().parent.parent / "check_index.py")


def run_check(index_dir: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, CHECK_SCRIPT],
        env={"INDEX_PERSIST_DIR": str(index_dir), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )


def write_vector_store(index_dir: Path, dim: int) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "default__vector_store.json").write_text(
        json.dumps({"embedding_dict": {"node-1": [0.0] * dim}})
    )


def test_missing_index_passes(tmp_path):
    result = run_check(tmp_path / "empty")
    assert result.returncode == 0, result.stdout + result.stderr


def test_matching_index_passes(tmp_path):
    write_vector_store(tmp_path / "index", 384)  # bge-small dimension
    result = run_check(tmp_path / "index")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Index OK" in result.stdout


def test_old_gemini_index_fails_build(tmp_path):
    write_vector_store(tmp_path / "index", 3072)  # old Gemini dimension
    result = run_check(tmp_path / "index")
    assert result.returncode == 1
    assert "Rebuild the index" in result.stdout

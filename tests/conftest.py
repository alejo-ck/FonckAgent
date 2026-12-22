import json
from pathlib import Path

import pytest


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    path = tmp_path / "workspace"
    path.mkdir()
    return path


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "fonck-data"
    monkeypatch.setenv("FONCK_DATA_DIR", str(path))
    return path


@pytest.fixture
def config_file(
    tmp_path: Path,
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(f"trusted_roots = [{json.dumps(str(workspace))}]\n")
    monkeypatch.setenv("FONCK_CONFIG_FILE", str(path))
    return path

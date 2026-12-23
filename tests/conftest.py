import json
from pathlib import Path

import pytest

from fonck_agent import config


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    path = tmp_path / "workspace"
    path.mkdir()
    return path


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "fonck-data"
    monkeypatch.setattr(config, "DEFAULT_DATA_DIR", str(path))
    return path


@pytest.fixture
def config_file(data_dir: Path, workspace: Path) -> Path:
    path = data_dir / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"trusted_roots = [{json.dumps(str(workspace))}]\n")
    return path

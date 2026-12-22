import os
from pathlib import Path

import pytest


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("deepseek") is None:
        return
    enabled = os.getenv("FONCK_RUN_DEEPSEEK_TESTS") == "1"
    llm_keys_file = Path(os.getenv("FONCK_LLM_KEYS_FILE", "~/.fonck/secrets/llm_keys.json")).expanduser()
    if not enabled or not llm_keys_file.is_file():
        pytest.skip("DeepSeek tests require explicit opt-in and ~/.fonck/secrets/llm_keys.json")

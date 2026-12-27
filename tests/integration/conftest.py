import pytest

from fonck_agent.config import default_data_dir


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-deepseek",
        action="store_true",
        default=False,
        help="Run opt-in live DeepSeek tests",
    )
    parser.addoption(
        "--run-browser",
        action="store_true",
        default=False,
        help="Run opt-in tests that drive a real Playwright browser",
    )


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("browser") is not None:
        if not item.config.getoption("--run-browser"):
            pytest.skip("Browser tests require --run-browser and a local Chromium install")
        return
    if item.get_closest_marker("deepseek") is None:
        return
    llm_keys_file = default_data_dir() / "secrets" / "llm_keys.json"
    enabled = item.config.getoption("--run-deepseek")
    if not enabled or not llm_keys_file.is_file():
        pytest.skip(
            "DeepSeek tests require --run-deepseek and ~/.fonck/secrets/llm_keys.json"
        )

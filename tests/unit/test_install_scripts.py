import os
import stat
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = [REPO_ROOT / "scripts" / "install.sh", REPO_ROOT / "scripts" / "uninstall.sh"]


def _write_executable(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _run(
    script: Path, args: list[str], *, env: dict[str, str], cwd: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        check=False,
    )


def _run_piped(
    script: Path, args: list[str], *, env: dict[str, str], cwd: Path
) -> subprocess.CompletedProcess[str]:
    """Run ``script`` as ``bash -s`` with its body on stdin, as curl piping does."""
    return subprocess.run(
        ["bash", "-s", "--", *args],
        input=script.read_text(encoding="utf-8"),
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        check=False,
    )


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.name)
def test_script_syntax_is_valid(script: Path) -> None:
    if not script.exists():
        pytest.skip("script is added by a later step")

    result = subprocess.run(
        ["bash", "-n", str(script)], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.name)
def test_script_is_executable(script: Path) -> None:
    if not script.exists():
        pytest.skip("script is added by a later step")

    assert script.stat().st_mode & stat.S_IXUSR


def _base_env(tmp_path: Path, *, uname: str, include_uv: bool) -> dict[str, str]:
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir(exist_ok=True)
    _write_executable(fake_bin / "uname", f"#!/usr/bin/env bash\necho {uname}\n")
    if include_uv:
        _write_executable(
            fake_bin / "uv",
            "#!/usr/bin/env bash\n"
            'if [ "$1" = "tool" ] && [ "$2" = "dir" ]; then echo "$HOME/.local/bin"; exit 0; fi\n'
            'echo "stub uv called: $*" >> "$UV_STUB_LOG"\n'
            "exit 0\n",
        )
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:/usr/bin:/bin"
    env["UV_STUB_LOG"] = str(tmp_path / "uv-stub.log")
    env["HOME"] = str(tmp_path / "home")
    (tmp_path / "home").mkdir(exist_ok=True)
    env.pop("FONCK_NO_AUTO_UPDATE", None)
    return env


def test_install_refuses_non_macos(tmp_path: Path) -> None:
    env = _base_env(tmp_path, uname="Linux", include_uv=True)

    result = _run(
        REPO_ROOT / "scripts" / "install.sh", ["--no-verify"], env=env, cwd=tmp_path
    )

    assert result.returncode != 0
    assert "macOS only" in result.stdout + result.stderr
    assert not Path(env["UV_STUB_LOG"]).exists()


def test_install_requires_uv(tmp_path: Path) -> None:
    env = _base_env(tmp_path, uname="Darwin", include_uv=False)

    result = _run(
        REPO_ROOT / "scripts" / "install.sh", ["--no-verify"], env=env, cwd=tmp_path
    )

    assert result.returncode != 0
    assert "uv is required" in result.stdout + result.stderr


def _seed_home_data(tmp_path: Path) -> Path:
    data = tmp_path / "home" / ".fonck"
    (data / "llm").mkdir(parents=True, exist_ok=True)
    (data / "sessions.db").write_text("db", encoding="utf-8")
    (data / "llm" / "config.json").write_text("{}", encoding="utf-8")
    return data


def _uv_log(tmp_path: Path) -> str:
    log = tmp_path / "uv-stub.log"
    return log.read_text(encoding="utf-8") if log.exists() else ""


def test_uninstall_calls_uv_and_keeps_user_data(tmp_path: Path) -> None:
    env = _base_env(tmp_path, uname="Darwin", include_uv=True)
    data = _seed_home_data(tmp_path)

    result = _run(REPO_ROOT / "scripts" / "uninstall.sh", [], env=env, cwd=tmp_path)

    assert result.returncode == 0
    assert "tool uninstall fonck-agent" in _uv_log(tmp_path)
    assert data.exists()
    assert "left untouched" in result.stdout


def test_uninstall_purges_user_data_with_yes(tmp_path: Path) -> None:
    env = _base_env(tmp_path, uname="Darwin", include_uv=True)
    data = _seed_home_data(tmp_path)

    result = _run(
        REPO_ROOT / "scripts" / "uninstall.sh",
        ["--purge-data", "--yes"],
        env=env,
        cwd=tmp_path,
    )

    assert result.returncode == 0
    assert "tool uninstall fonck-agent" in _uv_log(tmp_path)
    assert not data.exists()


def test_uninstall_keeps_user_data_when_purge_is_not_interactive(
    tmp_path: Path,
) -> None:
    env = _base_env(tmp_path, uname="Darwin", include_uv=True)
    data = _seed_home_data(tmp_path)

    result = _run(
        REPO_ROOT / "scripts" / "uninstall.sh",
        ["--purge-data"],
        env=env,
        cwd=tmp_path,
    )

    assert result.returncode == 0
    assert data.exists()
    assert "Left" in result.stdout


def _install_stub_uv(fake_bin: Path) -> Path:
    """Write a stub `uv` that "installs" a stub `fonck` binary into the tool bin dir."""
    body = (
        "#!/usr/bin/env bash\n"
        'log="${UV_STUB_LOG:-/dev/null}"\n'
        'echo "uv $*" >> "$log"\n'
        'bin_dir="${UV_TOOL_BIN_DIR:-$HOME/.local/bin}"\n'
        'if [ "$1" = "tool" ] && [ "$2" = "dir" ]; then echo "$bin_dir"; exit 0; fi\n'
        'if [ "$1" = "tool" ] && [ "$2" = "install" ]; then\n'
        '  if [ "${UV_STUB_INSTALLS_BINARY:-1}" = "1" ]; then\n'
        '    mkdir -p "$bin_dir"\n'
        "    cat > \"$bin_dir/fonck\" <<'STUB'\n"
        "#!/usr/bin/env bash\n"
        'if [ -n "$UV_STUB_FAIL_ARGS" ] && [ "$*" = "$UV_STUB_FAIL_ARGS" ]; then\n'
        '  echo "stub fonck failed: $*" >&2\n'
        "  exit 1\n"
        "fi\n"
        'if [ "$1" = "--version" ]; then echo "fonck 0.1.0"; exit 0; fi\n'
        "exit 0\n"
        "STUB\n"
        '    chmod +x "$bin_dir/fonck"\n'
        "  fi\n"
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )
    return _write_executable(fake_bin / "uv", body)


def _stub_install_env(
    tmp_path: Path, *, installs_binary: bool = True, fail_args: str = ""
) -> tuple[dict[str, str], Path]:
    env = _base_env(tmp_path, uname="Darwin", include_uv=False)
    bin_dir = tmp_path / "tool-bin"
    bin_dir.mkdir()
    env["UV_TOOL_BIN_DIR"] = str(bin_dir)
    env["UV_STUB_LOG"] = str(tmp_path / "uv-stub.log")
    env["UV_STUB_INSTALLS_BINARY"] = "1" if installs_binary else "0"
    if fail_args:
        env["UV_STUB_FAIL_ARGS"] = fail_args
    _install_stub_uv(tmp_path / "fake-bin")
    return env, bin_dir


def _install_log(tmp_path: Path) -> str:
    log = tmp_path / "uv-stub.log"
    return log.read_text(encoding="utf-8") if log.exists() else ""


def test_install_verifies_the_installed_binary(tmp_path: Path) -> None:
    env, bin_dir = _stub_install_env(tmp_path)

    result = _run(REPO_ROOT / "scripts" / "install.sh", [], env=env, cwd=tmp_path)

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert f"ok: {bin_dir}/fonck --version" in output
    assert f"ok: {bin_dir}/fonck --help" in output
    assert f"ok: {bin_dir}/fonck models show" in output
    assert (
        "tool install --force git+https://github.com/alejo-ck/FonckAgent"
        in _install_log(tmp_path)
    )


def test_install_fails_when_the_binary_is_missing(tmp_path: Path) -> None:
    env, _ = _stub_install_env(tmp_path, installs_binary=False)

    result = _run(REPO_ROOT / "scripts" / "install.sh", [], env=env, cwd=tmp_path)

    assert result.returncode != 0
    assert "was not created" in result.stdout + result.stderr


def test_install_fails_when_the_binary_cannot_report_its_version(
    tmp_path: Path,
) -> None:
    env, bin_dir = _stub_install_env(tmp_path, fail_args="--version")

    result = _run(REPO_ROOT / "scripts" / "install.sh", [], env=env, cwd=tmp_path)

    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert f"FAILED: {bin_dir}/fonck --version" in output


def test_install_warns_about_an_unconfigured_provider_but_succeeds(
    tmp_path: Path,
) -> None:
    env, bin_dir = _stub_install_env(tmp_path, fail_args="models show")

    result = _run(REPO_ROOT / "scripts" / "install.sh", [], env=env, cwd=tmp_path)

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert f"warning: {bin_dir}/fonck models show exited non-zero" in output
    assert "fonck models add PROVIDER BASE_URL MODEL" in output


def test_install_no_verify_skips_the_verification_commands(tmp_path: Path) -> None:
    env, bin_dir = _stub_install_env(tmp_path, installs_binary=False)

    result = _run(
        REPO_ROOT / "scripts" / "install.sh", ["--no-verify"], env=env, cwd=tmp_path
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Verifying" not in result.stdout
    assert not (bin_dir / "fonck").exists()


def test_piped_install_uses_the_https_source(tmp_path: Path) -> None:
    env, bin_dir = _stub_install_env(tmp_path)

    result = _run_piped(
        REPO_ROOT / "scripts" / "install.sh", [], env=env, cwd=tmp_path
    )

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "unbound variable" not in output
    assert (
        "tool install --force git+https://github.com/alejo-ck/FonckAgent"
        in _install_log(tmp_path)
    )
    assert f"ok: {bin_dir}/fonck --version" in output


def test_piped_install_rejects_from_dot(tmp_path: Path) -> None:
    env, _ = _stub_install_env(tmp_path)

    result = _run_piped(
        REPO_ROOT / "scripts" / "install.sh", ["--from", "."], env=env, cwd=tmp_path
    )

    output = result.stdout + result.stderr
    assert result.returncode == 2, output
    assert "--from ." in output
    assert "piped into bash" in output
    assert "tool install" not in _install_log(tmp_path)


def test_install_from_dot_resolves_the_checkout(tmp_path: Path) -> None:
    env, _ = _stub_install_env(tmp_path)

    result = _run(
        REPO_ROOT / "scripts" / "install.sh",
        ["--from", ".", "--no-verify"],
        env=env,
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"tool install --force {REPO_ROOT}" in _install_log(tmp_path)


def test_install_ssh_flag_uses_the_ssh_source(tmp_path: Path) -> None:
    env, _ = _stub_install_env(tmp_path)

    result = _run(
        REPO_ROOT / "scripts" / "install.sh", ["--ssh", "--no-verify"], env=env, cwd=tmp_path
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        "tool install --force git+ssh://git@github.com/alejo-ck/FonckAgent"
        in _install_log(tmp_path)
    )


def test_install_rejects_ssh_combined_with_from(tmp_path: Path) -> None:
    env, _ = _stub_install_env(tmp_path)

    result = _run(
        REPO_ROOT / "scripts" / "install.sh",
        ["--ssh", "--from", "/tmp", "--no-verify"],
        env=env,
        cwd=tmp_path,
    )

    output = result.stdout + result.stderr
    assert result.returncode == 2, output
    assert "--ssh cannot be combined with --from" in output
    assert "tool install" not in _install_log(tmp_path)


def test_install_with_browser_adds_the_browser_packages(tmp_path: Path) -> None:
    env, bin_dir = _stub_install_env(tmp_path)

    result = _run(
        REPO_ROOT / "scripts" / "install.sh",
        ["--with-browser"],
        env=env,
        cwd=tmp_path,
    )

    output = result.stdout + result.stderr
    log = _install_log(tmp_path)
    assert result.returncode == 0, output
    assert (
        "tool install --force --with playwright --with protego --with httpx "
        "git+https://github.com/alejo-ck/FonckAgent" in log
    )
    assert "playwright install chromium" in log
    assert f"ok: {bin_dir}/fonck tools" in output


def test_install_without_the_browser_flag_skips_playwright(tmp_path: Path) -> None:
    env, bin_dir = _stub_install_env(tmp_path)

    result = _run(REPO_ROOT / "scripts" / "install.sh", [], env=env, cwd=tmp_path)

    output = result.stdout + result.stderr
    log = _install_log(tmp_path)
    assert result.returncode == 0, output
    assert "--with playwright" not in log
    assert "playwright install chromium" not in log
    assert f"ok: {bin_dir}/fonck tools" not in output


def test_install_usage_documents_the_browser_flag(tmp_path: Path) -> None:
    env, _ = _stub_install_env(tmp_path)

    result = _run(REPO_ROOT / "scripts" / "install.sh", ["--help"], env=env, cwd=tmp_path)

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "--with-browser" in output
    assert "tool install" not in _install_log(tmp_path)

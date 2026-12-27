#!/usr/bin/env bash
# Installs fonck as a user-level uv tool so it runs from any terminal.
set -euo pipefail

DEFAULT_SOURCE="git+https://github.com/alejo-ck/FonckAgent"
SSH_SOURCE="git+ssh://git@github.com/alejo-ck/FonckAgent"
PACKAGE="fonck-agent"

usage() {
  cat <<'USAGE'
Usage: scripts/install.sh [OPTIONS]

Installs FonckAgent as a user-level CLI with `uv tool install`. The installed
`fonck` refreshes itself from the same source every time it starts.

Run it from a checkout, or straight from GitHub without cloning:

  ./scripts/install.sh
  curl -fsSL https://raw.githubusercontent.com/alejo-ck/FonckAgent/main/scripts/install.sh | bash

Options:
  --from <path-or-url>  Install from a local checkout or a git URL
                        (default: git+https://github.com/alejo-ck/FonckAgent).
                        Use `--from .` to install the checkout that contains
                        this script; it is rejected when the script is piped.
  --ssh                 Install from git+ssh://git@github.com/alejo-ck/FonckAgent
                        instead of the HTTPS source (needs a GitHub SSH key).
                        Cannot be combined with --from.
  --with-browser        Also install the browser extra (playwright, protego,
                        httpx) and download Chromium for the `browser` and
                        `crawl` tools. Adds a few hundred megabytes and needs a
                        network connection.
  --no-verify           Skip the post-install verification commands.
  -h, --help            Show this message.

Nothing under ~/.fonck is read or written, apart from the verification
commands printing the current configuration.
USAGE
}

source_spec=""
use_ssh=0
verify=1
with_browser=0

while [ $# -gt 0 ]; do
  case "$1" in
    --from)
      [ $# -ge 2 ] || { echo "Error: --from requires a value" >&2; exit 2; }
      source_spec="$2"
      shift 2
      ;;
    --from=*)
      source_spec="${1#--from=}"
      shift
      ;;
    --ssh)
      use_ssh=1
      shift
      ;;
    --with-browser)
      with_browser=1
      shift
      ;;
    --no-verify)
      verify=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ -n "$source_spec" ] && [ "$use_ssh" -eq 1 ]; then
  echo "Error: --ssh cannot be combined with --from" >&2
  exit 2
fi

if [ -z "$source_spec" ]; then
  if [ "$use_ssh" -eq 1 ]; then
    source_spec="$SSH_SOURCE"
  else
    source_spec="$DEFAULT_SOURCE"
  fi
fi

if [ "$(uname -s)" != "Darwin" ]; then
  echo "Error: this installer supports macOS only. Windows support is tracked as milestone M6; Linux is unverified." >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv is required but was not found on PATH." >&2
  echo "Install it from https://docs.astral.sh/uv/ and run this script again." >&2
  exit 1
fi

# BASH_SOURCE is unset when this script is piped into bash, so resolve the
# script's own directory only when there is a file behind it.
script_path="${BASH_SOURCE[0]:-}"
script_dir=""
if [ -n "$script_path" ]; then
  script_dir="$(cd "$(dirname "$script_path")" && pwd)"
fi

if [ "$source_spec" = "." ] || [ "$source_spec" = "./" ]; then
  if [ -z "$script_dir" ]; then
    echo "Error: --from . installs the checkout this script sits in, but the" >&2
    echo "script was piped into bash so there is no checkout. Clone the" >&2
    echo "repository and run ./scripts/install.sh --from . instead." >&2
    exit 2
  fi
  source_spec="$(cd "$script_dir/.." && pwd)"
fi

echo "Installing $PACKAGE from $source_spec"
if [ "$with_browser" -eq 1 ]; then
  uv tool install --force \
    --with playwright --with protego --with httpx \
    "$source_spec"
  echo "Downloading Chromium for the browser tools"
  tool_python="$(uv tool dir)/fonck-agent/bin/python"
  if [ -x "$tool_python" ]; then
    "$tool_python" -m playwright install chromium
  else
    uv tool run --from playwright playwright install chromium
  fi
else
  uv tool install --force "$source_spec"
fi

bin_dir="$(uv tool dir --bin)"
case ":$PATH:" in
  *":$bin_dir:"*) ;;
  *)
    echo
    echo "Note: $bin_dir is not on your PATH. Add it to your shell profile:"
    echo "  export PATH=\"$bin_dir:\$PATH\""
    echo "or run: uv tool update-shell"
    ;;
esac

if [ "$verify" -eq 1 ]; then
  echo
  echo "Verifying the installed CLI from a temporary directory"
  verify_dir="$(mktemp -d)"
  trap 'rm -rf "$verify_dir"' EXIT
  installed="$bin_dir/fonck"
  if [ ! -x "$installed" ]; then
    echo "  FAILED: $installed was not created" >&2
    exit 1
  fi
  warnings=0
  verify_list="--version
--help
models show"
  if [ "$with_browser" -eq 1 ]; then
    verify_list="$verify_list
tools"
  fi
  while IFS= read -r args; do
    # shellcheck disable=SC2086
    if (cd "$verify_dir" && FONCK_NO_AUTO_UPDATE=1 "$installed" $args >/dev/null </dev/null); then
      echo "  ok: $installed $args"
      continue
    fi
    if [ "$args" = "--version" ]; then
      echo "  FAILED: $installed $args" >&2
      exit 1
    fi
    warnings=$((warnings + 1))
    echo "  warning: $installed $args exited non-zero" >&2
  done <<EOF
$verify_list
EOF
  if [ "$warnings" -gt 0 ]; then
    echo "  The installed CLI works, but some checks need a configured model provider."
    echo "  Configure one with: fonck models add PROVIDER BASE_URL MODEL"
  fi
fi

echo
echo "Installed. Start it with: fonck"
echo "It updates itself from $source_spec on every start; run this script again or"
echo "just start fonck to pick up new versions. Install from a local checkout with"
echo "'scripts/install.sh --from .' to keep a working tree's code while developing,"
echo "or with --ssh ($SSH_SOURCE) if you would rather not use HTTPS."
echo "Uninstall with scripts/uninstall.sh (~/.fonck data is left in place):"
echo "  curl -fsSL https://raw.githubusercontent.com/alejo-ck/FonckAgent/main/scripts/uninstall.sh | bash"

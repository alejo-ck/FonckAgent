#!/usr/bin/env bash
# Installs fonck as a user-level uv tool so it runs from any terminal.
set -euo pipefail

DEFAULT_SOURCE="git+ssh://git@github.com/alejo-ck/FonckAgent"
HTTPS_SOURCE="git+https://github.com/alejo-ck/FonckAgent"
PACKAGE="fonck-agent"

usage() {
  cat <<'USAGE'
Usage: scripts/install.sh [OPTIONS]

Installs FonckAgent as a user-level CLI with `uv tool install`. The installed
`fonck` refreshes itself from the same source every time it starts.

Options:
  --from <path-or-url>  Install from a local checkout or a git URL
                        (default: git+ssh://git@github.com/alejo-ck/FonckAgent).
                        Use `--from .` to install the checkout that contains
                        this script.
  --no-verify           Skip the post-install verification commands.
  -h, --help            Show this message.

Nothing under ~/.fonck is read or written, apart from the verification
commands printing the current configuration.
USAGE
}

source_spec="$DEFAULT_SOURCE"
verify=1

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

if [ "$(uname -s)" != "Darwin" ]; then
  echo "Error: this installer supports macOS only. Windows support is tracked as milestone M6; Linux is unverified." >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv is required but was not found on PATH." >&2
  echo "Install it from https://docs.astral.sh/uv/ and run this script again." >&2
  exit 1
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "$source_spec" = "." ] || [ "$source_spec" = "./" ]; then
  source_spec="$(cd "$script_dir/.." && pwd)"
fi

echo "Installing $PACKAGE from $source_spec"
uv tool install --force "$source_spec"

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
  for args in "--version" "--help" "models show"; do
    # shellcheck disable=SC2086
    if (cd "$verify_dir" && FONCK_NO_AUTO_UPDATE=1 "$installed" $args >/dev/null); then
      echo "  ok: $installed $args"
      continue
    fi
    if [ "$args" = "--version" ]; then
      echo "  FAILED: $installed $args" >&2
      exit 1
    fi
    warnings=$((warnings + 1))
    echo "  warning: $installed $args exited non-zero" >&2
  done
  if [ "$warnings" -gt 0 ]; then
    echo "  The installed CLI works, but some checks need a configured model provider."
    echo "  Configure one with: fonck models add PROVIDER BASE_URL MODEL"
  fi
fi

echo
echo "Installed. Start it with: fonck"
echo "It updates itself from $source_spec on every start; run this script again or"
echo "just start fonck to pick up new versions. Install from a local checkout with"
echo "'scripts/install.sh --from .' to keep a working tree's code while developing."
echo "The HTTPS source works once the repository is public:"
echo "  scripts/install.sh --from $HTTPS_SOURCE"
echo "Uninstall with scripts/uninstall.sh (~/.fonck data is left in place)."

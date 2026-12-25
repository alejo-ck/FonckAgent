#!/usr/bin/env bash
# Removes the installed fonck CLI. User data in ~/.fonck is kept unless asked.
set -euo pipefail

PACKAGE="fonck-agent"

usage() {
  cat <<'USAGE'
Usage: scripts/uninstall.sh [OPTIONS]

Removes the installed fonck CLI with `uv tool uninstall fonck-agent`.

Options:
  --purge-data  Also delete the FonckAgent data directory (~/.fonck). On a
                terminal this asks for confirmation first; combine with --yes
                to skip the question in scripts.
  --yes         Answer yes to the data removal confirmation.
  -h, --help    Show this message.

By default user data (config.toml, llm/, secrets/, sessions.db, skills/) is
never touched.
USAGE
}

purge_data=0
assume_yes=0

while [ $# -gt 0 ]; do
  case "$1" in
    --purge-data)
      purge_data=1
      shift
      ;;
    --yes|-y)
      assume_yes=1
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

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv is required but was not found on PATH." >&2
  exit 1
fi

data_dir="${FONCK_DATA_DIR:-$HOME/.fonck}"
data_dir="${data_dir%/}"

confirm() {
  question="$1"
  if [ "$assume_yes" -eq 1 ]; then
    return 0
  fi
  if [ ! -t 0 ]; then
    return 1
  fi
  printf '%s [y/N] ' "$question"
  read -r answer || return 1
  case "$answer" in
    y|Y|yes|YES) return 0 ;;
    *) return 1 ;;
  esac
}

remove_data() {
  case "$data_dir" in
    ""|"/"|"$HOME")
      echo "Refusing to remove '$data_dir': unsafe path." >&2
      return 1
      ;;
  esac
  case "$data_dir" in
    "$HOME"/*) ;;
    *)
      echo "Refusing to remove '$data_dir': not a directory under $HOME." >&2
      return 1
      ;;
  esac
  if [ ! -e "$data_dir" ]; then
    echo "Nothing to remove: $data_dir does not exist."
    return 0
  fi
  rm -rf "$data_dir"
  echo "Removed $data_dir"
}

echo "Uninstalling $PACKAGE"
if uv tool uninstall "$PACKAGE"; then
  echo "Removed the fonck CLI."
else
  echo "fonck was not installed; continuing."
fi

if [ "$purge_data" -eq 1 ]; then
  echo
  echo "Data directory: $data_dir"
  if [ -d "$data_dir" ]; then
    echo "Contents:"
    ls -A "$data_dir" | sed 's/^/  /'
  fi
  if confirm "Delete $data_dir and everything in it?"; then
    remove_data
  else
    echo "Left $data_dir in place. Remove it manually with: rm -rf \"$data_dir\""
  fi
  exit 0
fi

echo
echo "User data was left untouched: $data_dir"
if [ -t 0 ] && confirm "Remove $data_dir data?"; then
  remove_data
else
  echo "Remove it manually with: rm -rf \"$data_dir\""
fi

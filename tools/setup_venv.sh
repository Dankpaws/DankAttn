#!/bin/sh
# Create or repair the OpenAI front end's Python environment (<root>/.venv), used by install.sh and update.sh.
#
#   sh tools/setup_venv.sh [--force]
#
# Installs the exact, tested versions in requirements.lock (DANKATTN_DEPS=latest: the newest versions
# requirements.txt allows instead). Nothing is changed when .venv already matches the lock file and passes
# server/selfcheck.py. Otherwise a fresh environment is built in place of the old one (moved aside to .venv.prev),
# checked, and kept only if server/selfcheck.py passes; on failure the old environment is put back unchanged.
# Env: PYTHON (interpreter for a new environment, 3.11+), DANKATTN_DEPS (lock | latest)
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$ROOT/.venv"
PREV="$ROOT/.venv.prev"
STAMP="$VENV/.dankattn-requirements"
FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

say() { printf '\033[1;34m[dankattn]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[dankattn]\033[0m %s\n' "$*" >&2; }

MODE="${DANKATTN_DEPS:-lock}"
REQ="$ROOT/requirements.lock"
if [ "$MODE" = "latest" ] || [ ! -f "$REQ" ]; then REQ="$ROOT/requirements.txt"; MODE=latest; fi
want="$MODE $(shasum -a 256 "$REQ" | cut -d' ' -f1)"

selfcheck() { "$1/bin/python" "$ROOT/server/selfcheck.py"; }

HEALTHY=0
if [ -x "$VENV/bin/python" ] && selfcheck "$VENV" >/dev/null 2>&1; then HEALTHY=1; fi
# Up to date and healthy: nothing to do
if [ "$FORCE" -eq 0 ] && [ "$HEALTHY" -eq 1 ] && [ "$(cat "$STAMP" 2>/dev/null || true)" = "$want" ]; then
  say "Python environment OK ($MODE)"
  exit 0
fi
[ -x "$VENV/bin/python" ] && [ "$HEALTHY" -eq 0 ] && warn "Python environment fails its self-check; rebuilding it"

find_python() {
  # the interpreter the current environment was built from comes first (it may not be on PATH in this shell)
  base="$("$VENV/bin/python" -c 'import sys; print(sys._base_executable)' 2>/dev/null || true)"
  for cand in "${PYTHON:-}" "$base" python3.13 python3.12 python3.11 python3 /opt/homebrew/bin/python3 /usr/local/bin/python3 python3.14; do
    [ -n "$cand" ] || continue
    if command -v "$cand" >/dev/null 2>&1 &&
       "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
      interpreter=$("$cand" -c 'import sys; print(sys._base_executable)') || continue
      case "$interpreter" in "$VENV"/*|"$PREV"/*) continue ;; esac
      [ -x "$interpreter" ] || continue
      echo "$interpreter"
      return 0
    fi
  done
  return 1
}
PY="$(find_python || true)"
if [ -z "$PY" ]; then
  if [ "$HEALTHY" -eq 1 ]; then  # works, just not the locked versions: keep it rather than fail
    warn "Keeping the current (working) Python environment: no Python 3.11+ found to rebuild it with the tested"
    warn "versions. Install one (brew install python@3.12) or set PYTHON=/path/to/python3, then re-run update.sh."
    exit 0
  fi
  warn "Python 3.11+ is required (brew install python@3.12, or set PYTHON=/path/to/python3)"
  exit 1
fi

build() {  # $1 requirements file
  rm -rf "$VENV"
  if command -v uv >/dev/null 2>&1; then
    uv venv --quiet --python "$PY" "$VENV" && uv pip install --quiet --python "$VENV/bin/python" -r "$1"
  else
    "$PY" -m venv "$VENV" && "$VENV/bin/python" -m pip install --quiet --upgrade pip &&
      "$VENV/bin/python" -m pip install --quiet -r "$1"
  fi
}

restore() {
  rm -rf "$VENV"
  [ -d "$PREV" ] && mv "$PREV" "$VENV"
  return 0
}

rm -rf "$PREV"
[ -d "$VENV" ] && mv "$VENV" "$PREV"
say "Installing Python packages ($MODE: $(basename "$REQ")) with $("$PY" --version 2>&1)..."
if build "$REQ" && selfcheck "$VENV"; then
  echo "$want" > "$STAMP"
  say "Python environment ready (previous one kept at .venv.prev)"
  exit 0
fi
if [ "$MODE" = "latest" ] && [ -f "$ROOT/requirements.lock" ]; then
  warn "The newest dependency versions fail the self-check; installing the tested set (requirements.lock)"
  want="lock $(shasum -a 256 "$ROOT/requirements.lock" | cut -d' ' -f1)"
  if build "$ROOT/requirements.lock" && selfcheck "$VENV"; then
    echo "$want" > "$STAMP"
    say "Python environment ready (tested set)"
    exit 0
  fi
fi
restore
warn "Could not build a working Python environment; the previous one (if any) is unchanged."
warn "Please report this with the output above: https://github.com/Dankpaws/DankAttn/issues"
exit 1

#!/bin/sh
# Pull the latest DankAttn changes and rebuild any installed engine binaries.
# Usage: sh update.sh [qwen4|inkling2|hy4|ernie55|all]
set -e
cd "$(dirname "$0")"

# The whole script is one function so the shell has read all of it before `git pull` replaces this file.
main() {

  before="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  req_before="$(git rev-parse HEAD:requirements.txt 2>/dev/null || true)"
  git pull --ff-only
  after="$(git describe --tags --always 2>/dev/null || git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  req_after="$(git rev-parse HEAD:requirements.txt 2>/dev/null || true)"

  # Every update: make sure the Python environment matches requirements.lock and passes its self-check (a no-op
  # taking about a second when it does; otherwise rebuilt, with the old environment kept on failure)
  if [ -d .venv ] || [ "$req_before" != "$req_after" ]; then
    sh tools/setup_venv.sh || echo "warning: the Python environment could not be updated; the previous one is unchanged"
  fi

  [ -f bin/dankattn ] && chmod +x bin/dankattn

  target="${1:-auto}"
  built=0

  if [ "$target" = "inkling2" ] || [ "$target" = "all" ] || { [ "$target" = "auto" ] && [ -x build/dankattn-inkling2 ]; }; then
    sh inkling2/build_inkling2.sh
    built=1
  fi
  if [ "$target" = "hy4" ] || [ "$target" = "all" ] || { [ "$target" = "auto" ] && [ -x build/dankattn-hy4 ]; }; then
    sh hy4/build_hy4.sh
    built=1
  fi
  if [ "$target" = "ernie55" ] || [ "$target" = "all" ] || { [ "$target" = "auto" ] && [ -x build/dankattn-ernie55 ]; }; then
    sh ernie55/build_ernie55.sh
    built=1
  fi
  if [ "$target" = "qwen4" ] || [ "$target" = "all" ] || { [ "$target" = "auto" ] && [ -x build/dankattn ]; }; then
    sh build.sh qwen4
    built=1
  fi

  if [ "$built" -eq 0 ]; then
    echo "No existing binaries found in build/. Build one with:"
    echo "  sh build.sh qwen4               # Qwen4-35B-A3B"
    echo "  sh inkling2/build_inkling2.sh   # Inkling-2-Mini"
    echo "  sh hy4/build_hy4.sh             # Hy4-flash"
    echo "  sh ernie55/build_ernie55.sh     # ERNIE-5.5-Flash-Preview"
  fi

  echo "DankAttn updated: $before -> $after"
  echo "If a server is running, restart it to load the new binary (existing model packs do not need to be re-downloaded unless noted in the release)."
}
main "$@"
exit $?

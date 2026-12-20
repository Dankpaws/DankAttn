#!/bin/sh
# Pull the latest DankAttn release (or branch) and rebuild any installed engine binaries.
# Usage: sh update.sh [--main | --ref <tag|branch>] [qwen4|inkling2|hy4|ernie55|nemochonk|all]
set -e
cd "$(dirname "$0")"

# The whole script is one function so the shell has read all of it before git updates this file.
main() {

  ref="${DANKATTN_REF:-}"
  target="auto"
  while [ $# -gt 0 ]; do
    case "$1" in
      --main) ref="main"; shift ;;
      --ref)
        [ $# -ge 2 ] || { echo "error: --ref requires a tag or branch name" >&2; exit 64; }
        ref="$2"; shift 2 ;;
      -h|--help)
        echo "Usage: sh update.sh [--main | --ref <tag|branch>] [qwen4|inkling2|hy4|ernie55|nemochonk|all]"
        echo "  Default: fast-forwards current branch, or advances a release-tag install to the latest v* tag."
        echo "  --main   Switch to / fast-forward origin/main (development HEAD)."
        echo "  --ref    Switch to a specific release tag or branch."
        exit 0
        ;;
      qwen4|inkling2|hy4|ernie55|nemochonk|all|auto) target="$1"; shift ;;
      *) echo "Unknown option or target: $1" >&2; exit 64 ;;
    esac
  done

  before="$(git describe --tags --exact-match 2>/dev/null || git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  old_head="$(git rev-parse HEAD)"
  req_before="$(git rev-parse HEAD:requirements.txt 2>/dev/null || true)"

  # Use the same checkout and recovery logic as a new installer.
  # Sync may switch the checkout before a later Git operation fails.
  sync_rc=0
  sh install.sh --sync-checkout "$ref" "$target" || sync_rc=$?

  after="$(git describe --tags --exact-match 2>/dev/null || git describe --tags --always 2>/dev/null || git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  req_after="$(git rev-parse HEAD:requirements.txt 2>/dev/null || true)"

  # A failed setup or build must never leave a previous revision executable.
  # Remember installed targets so an automatic retry still rebuilds them.
  new_head="$(git rev-parse --verify HEAD)"
  # Resolve the destination build interface before touching installed binaries.
  # Older tags predate both NemoChonk and automatic freshness checks.
  supported=""
  for engine in qwen4 inkling2 hy4 ernie55 nemochonk; do
    if grep -Eq "^[[:space:]]*$engine[|)]" build.sh; then
      supported="$supported $engine"
    fi
  done
  if [ "$old_head" != "$new_head" ]; then
    mkdir -p build
    : > build/.setup-incomplete
    for exe in build/dankattn build/dankattn-inkling2 build/dankattn-hy4 build/dankattn-ernie55 build/dankattn-nemochonk; do
      if [ -x "$exe" ]; then
        : > "$exe.rebuild"
        rm -f "$exe"
      fi
      rm -f "$exe.revision"
    done
  fi

  [ "$sync_rc" -eq 0 ] || exit "$sync_rc"

  # Every update: make sure the Python environment matches requirements.lock and passes its self-check (a no-op
  # taking about a second when it does; otherwise rebuilt, with the old environment kept on failure)
  if [ -d .venv ] || [ "$req_before" != "$req_after" ] || [ -f build/.setup-incomplete ]; then
    mkdir -p build
    : > build/.setup-incomplete
    sh tools/setup_venv.sh || {
      echo "error: source is at $after but Python setup failed. Repair it and rerun the update before restarting." >&2
      exit 1
    }
    rm -f build/.setup-incomplete
  fi

  [ -f bin/dankattn ] && chmod +x bin/dankattn

  rebuild() {
    engine=$1
    exe=$2
    case "$target" in
      all|"$engine") ;;
      auto) [ -x "$exe" ] || [ -f "$exe.rebuild" ] || return 0 ;;
      *) return 0 ;;
    esac
    case " $supported " in
      *" $engine "*) ;;
      *) echo "Skipping $engine (unavailable in $after)" >&2; return 0 ;;
    esac
    if [ "$target" = auto ] && grep -q -- '--auto' build.sh; then
      sh build.sh --auto "$engine"
    else
      sh build.sh "$engine"
    fi
    [ -x "$exe" ] || { echo "Build did not produce $exe" >&2; exit 1; }
    built=1
  }

  built=0
  rebuild inkling2 build/dankattn-inkling2
  rebuild hy4 build/dankattn-hy4
  rebuild ernie55 build/dankattn-ernie55
  rebuild nemochonk build/dankattn-nemochonk
  rebuild qwen4 build/dankattn

  if [ "$built" -eq 0 ]; then
    echo "No existing binaries found in build/. Build one with:"
    echo "  sh build.sh qwen4               # Qwen4-35B-A3B"
    echo "  sh inkling2/build_inkling2.sh   # Inkling-2-Mini"
    echo "  sh hy4/build_hy4.sh             # Hy4-flash"
    echo "  sh ernie55/build_ernie55.sh     # ERNIE-5.5-Flash-Preview"
    echo "  sh build.sh nemochonk           # NemoChonk-Nano-95B-A7B-Preview (experimental)"
  fi

  echo "DankAttn updated: $before -> $after"
  echo "If a server is running, restart it to load the new binary (existing model packs do not need to be re-downloaded unless noted in the release)."
}
main "$@"
exit $?

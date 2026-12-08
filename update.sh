#!/bin/sh
# Pull the latest DankAttn release (or branch) and rebuild any installed engine binaries.
# Usage: sh update.sh [--main | --ref <tag|branch>] [qwen4|inkling2|hy4|ernie55|all]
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
        echo "Usage: sh update.sh [--main | --ref <tag|branch>] [qwen4|inkling2|hy4|ernie55|all]"
        echo "  Default: fast-forwards current branch, or advances a release-tag install to the latest v* tag."
        echo "  --main   Switch to / fast-forward origin/main (development HEAD)."
        echo "  --ref    Switch to a specific release tag or branch."
        exit 0
        ;;
      qwen4|inkling2|hy4|ernie55|all|auto) target="$1"; shift ;;
      *) echo "Unknown option or target: $1" >&2; exit 64 ;;
    esac
  done

  before="$(git describe --tags --exact-match 2>/dev/null || git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  req_before="$(git rev-parse HEAD:requirements.txt 2>/dev/null || true)"

  branch="$(git symbolic-ref --short -q HEAD 2>/dev/null || true)"
  dirty="$(git status --porcelain 2>/dev/null || true)"

  if [ -n "$ref" ]; then
    [ -z "$dirty" ] || { echo "error: working tree has local changes; commit or stash them before switching to $ref" >&2; exit 1; }
    if git ls-remote --exit-code --tags origin "refs/tags/$ref" >/dev/null 2>&1; then
      git fetch --force origin "refs/tags/$ref:refs/tags/$ref"
      git checkout --detach "$ref"
    else
      git fetch origin "refs/heads/$ref:refs/remotes/origin/$ref"
      if [ "$branch" = "$ref" ]; then
        git merge --ff-only "origin/$ref"
      else
        git checkout -B "$ref" "origin/$ref"
      fi
    fi
  elif [ -n "$branch" ]; then
    git pull --ff-only
  else
    # Detached HEAD (default install.sh release-tag clone): advance to the latest v* release tag.
    [ -z "$dirty" ] || { echo "error: working tree has local changes; commit or stash them before updating" >&2; exit 1; }
    latest="$(git ls-remote --tags --refs --sort=-v:refname origin 'v*' 2>/dev/null | head -n 1 | sed 's|.*refs/tags/||' || true)"
    if [ -n "$latest" ]; then
      git fetch --force origin "refs/tags/$latest:refs/tags/$latest"
      git checkout --detach "$latest"
    else
      git fetch origin "refs/heads/main:refs/remotes/origin/main"
      git checkout --detach "origin/main"
    fi
  fi

  after="$(git describe --tags --exact-match 2>/dev/null || git describe --tags --always 2>/dev/null || git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  req_after="$(git rev-parse HEAD:requirements.txt 2>/dev/null || true)"

  # Every update: make sure the Python environment matches requirements.lock and passes its self-check (a no-op
  # taking about a second when it does; otherwise rebuilt, with the old environment kept on failure)
  if [ -d .venv ] || [ "$req_before" != "$req_after" ]; then
    sh tools/setup_venv.sh || echo "warning: the Python environment could not be updated; the previous one is unchanged"
  fi

  [ -f bin/dankattn ] && chmod +x bin/dankattn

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

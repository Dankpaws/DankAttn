#!/bin/sh
# DankAttn one-liner installer for Apple Silicon macOS.
#
# Remote install:
#   curl -fsSL https://raw.githubusercontent.com/Dankpaws/DankAttn/main/install.sh | sh
#
# Local install (inside an existing clone):
#   sh install.sh
#
# Env overrides:
#   DANKATTN_HOME   Install directory (default: current dir if inside a clone, else ~/.dankattn)
#   DANKATTN_BIN    Symlink directory for the `dankattn` CLI (default: ~/.local/bin)
#   DANKATTN_REPO   Git repo URL (default: https://github.com/Dankpaws/DankAttn.git)
#   DANKATTN_REF    Git tag or branch to install (default: latest release tag v*, fallback main)
#   DANKATTN_BRANCH Legacy alias for DANKATTN_REF
set -eu

REPO="${DANKATTN_REPO:-https://github.com/Dankpaws/DankAttn.git}"
REF="${DANKATTN_REF:-${DANKATTN_BRANCH:-}}"
BIN_DIR="${DANKATTN_BIN:-$HOME/.local/bin}"
SKIP_BUILD=0

say() { printf '\033[1;34m[dankattn]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[dankattn]\033[0m %s\n' "$*" >&2; }
die() { printf '\033[1;31m[dankattn]\033[0m %s\n' "$*" >&2; exit 1; }

# This code also runs from a pipe to recover older, single-tag installations.
# Keep discovery in the installer so it works before the new tree is available.
latest_tag() {
  tags=$(git ls-remote --tags --refs --sort=-v:refname "$1" 'v*') || return 1
  printf '%s\n' "$tags" | sed -n '1s|.*refs/tags/||p'
}

# Historical build scripts enumerate engine names in case arms.
supports_target() {
  git show "$1:build.sh" | grep -Eq "^[[:space:]]*$2[|)]"
}

check_target() {
  case "$requested" in
    auto|all) return 0 ;;
  esac
  supports_target "$1" "$requested" || die "$requested is unsupported by $1. Checkout unchanged."
}

sync_checkout() (
  cd "$1"
  [ -e .git ] || die "This installation is not a Git checkout."
  ref=$2
  requested=${3:-auto}
  tag=""
  # Older releases do not ignore downloaded packs or the previous environment.
  # Exclude only untracked runtime files. Tracked edits must still stop an update.
  tracked=$(git status --porcelain --untracked-files=no)
  extra=$(git ls-files --others --exclude-standard --directory --no-empty-directory \
    --exclude='/models/' --exclude='/.venv.prev/' --exclude='/pcache_*/')
  if [ -n "$tracked$extra" ]; then
    die "Local changes in $PWD. Inspect git status before updating. Keep downloaded models in place."
  fi

  branch=$(git symbolic-ref --short -q HEAD || true)
  if [ -z "$branch" ] && [ -z "$(git for-each-ref --count=1 --contains HEAD --format='%(refname)' refs/heads refs/tags refs/remotes)" ]; then
    die "This detached commit has no branch or tag. Save it on a branch before changing releases."
  fi
  if [ -z "$ref" ] && [ -n "$branch" ]; then
    if git rev-parse --verify -q '@{upstream}' >/dev/null; then
      git fetch
      check_target '@{upstream}'
      git merge --ff-only --no-overwrite-ignore '@{upstream}'
      exit 0
    fi
    # Earlier --main switches left single-tag clones without an upstream.
    ref=$branch
  elif [ -z "$ref" ]; then
    tag=$(latest_tag origin) || die "Cannot read release tags from origin."
    if [ -z "$tag" ]; then
      git fetch origin refs/heads/main
      check_target FETCH_HEAD
      git checkout --no-overwrite-ignore --detach FETCH_HEAD
      exit 0
    fi
  else
    git check-ref-format "refs/tags/$ref" || die "Invalid ref name."
    tag=$(git ls-remote --tags --refs origin "refs/tags/$ref") || die "Cannot read tags from origin."
    if [ -n "$tag" ]; then tag=$ref; fi
  fi
  if [ -n "$tag" ]; then
    git fetch origin "refs/tags/$tag:refs/tags/$tag"
    check_target "refs/tags/$tag"
    git checkout --no-overwrite-ignore --detach "refs/tags/$tag"
    exit 0
  fi

  git check-ref-format --branch "$ref" >/dev/null || die "Invalid branch name."
  remote="refs/remotes/origin/$ref"
  git fetch origin "refs/heads/$ref:$remote"
  check_target "$remote"
  if git show-ref -q --verify "refs/heads/$ref"; then
    git merge-base --is-ancestor "refs/heads/$ref" "$remote" ||
      die "Local $ref has commits outside origin/$ref. Resolve them before switching."
    if [ "$branch" != "$ref" ]; then git checkout --no-overwrite-ignore "$ref"; fi
    git merge --ff-only --no-overwrite-ignore "$remote"
  else
    git checkout --no-overwrite-ignore --no-track -b "$ref" "$remote"
  fi
  # A tag-only clone's default fetch does not include branch heads.
  if ! git config --get-all remote.origin.fetch | grep -Fxq -e "+refs/heads/$ref:$remote" -e '+refs/heads/*:refs/remotes/origin/*'; then
    git remote set-branches --add origin "$ref"
  fi
  git branch --set-upstream-to="origin/$ref" "$ref"
)

# Parse the installer in full before it can replace its own file.
main() {
  if [ "$#" -ge 2 ] && [ "$1" = --sync-checkout ]; then
    sync_checkout . "$2" "${3:-auto}"
    return
  fi

for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=1 ;;
    --main) REF="main" ;;
    -h|--help)
      echo "Usage: sh install.sh [--skip-build] [--main]"
      echo "  Default installs the latest release tag (v*). Pass --main for development HEAD."
      echo "Env: DANKATTN_HOME, DANKATTN_BIN, DANKATTN_REPO, DANKATTN_REF"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 64
      ;;
  esac
done

OS="$(uname -s)"
ARCH="$(uname -m)"

if [ "$SKIP_BUILD" -eq 0 ]; then
  if [ "$OS" != "Darwin" ] || [ "$ARCH" != "arm64" ]; then
    die "DankAttn requires Apple Silicon macOS (detected: $OS/$ARCH). Pass --skip-build for non-Mac development."
  fi
fi

# Detect hardware info on macOS
CHIP=""
RAM_GB=0
if [ "$OS" = "Darwin" ]; then
  CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')"
  MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
  RAM_GB="$((MEM_BYTES / 1073741824))"
  say "Detected: $CHIP (${RAM_GB} GB unified memory, macOS $(sw_vers -productVersion 2>/dev/null || echo unknown))"
fi

# Check prerequisites
command -v git >/dev/null 2>&1 || die "git is required. Install Xcode Command Line Tools with: xcode-select --install"

if [ "$SKIP_BUILD" -eq 0 ]; then
  if ! command -v clang++ >/dev/null 2>&1 || ! xcode-select -p >/dev/null 2>&1; then
    warn "Xcode Command Line Tools (clang++) are required to compile the Metal 4 engine (~2 seconds)."
    warn "Run: xcode-select --install"
    warn "Then re-run this installer."
    exit 1
  fi
fi

# Find Python 3.11+
find_python() {
  for cand in "${PYTHON:-}" python3.13 python3.12 python3.11 python3 /opt/homebrew/bin/python3 /usr/local/bin/python3 python3.14; do
    [ -n "$cand" ] || continue
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
        "$cand" -c 'import sys; print(sys._base_executable)'
        return 0
      fi
    fi
  done
  return 1
}

PY="$(find_python || true)"
if [ -z "$PY" ]; then
  die "Python 3.11+ is required for the OpenAI front end. Install via Homebrew (brew install python@3.12) or python.org, then re-run."
fi
say "Using Python: $PY ($("$PY" --version 2>&1))"

# Determine install directory: use current checkout if run inside DankAttn
if [ -n "${DANKATTN_HOME:-}" ]; then
  HOME_DIR="$DANKATTN_HOME"
elif [ -f "./engine/inkling2/inkling2.mm" ] && [ -f "./bin/dankattn" ]; then
  HOME_DIR="$(pwd)"
else
  HOME_DIR="$HOME/.dankattn"
fi

if [ -f "$HOME_DIR/engine/inkling2/inkling2.mm" ]; then
  say "Using existing DankAttn directory: $HOME_DIR"
  if [ -e "$HOME_DIR/.git" ] && { [ "$HOME_DIR" = "$HOME/.dankattn" ] || [ -n "${DANKATTN_HOME:-}" ]; }; then
    # Keep errexit active inside sync_checkout, even on a late Git failure.
    (
      cd "$HOME_DIR"
      old_head=$(git rev-parse --verify HEAD)
      invalidate_changed_checkout() {
        new_head=$(git rev-parse --verify HEAD)
        [ "$old_head" != "$new_head" ] || return 0
        mkdir -p build
        : > build/.setup-incomplete
        for exe in build/dankattn build/dankattn-inkling2 build/dankattn-hy4 build/dankattn-ernie55 build/dankattn-nemochonk; do
          if [ -x "$exe" ]; then
            : > "$exe.rebuild"
            rm -f "$exe"
          fi
          rm -f "$exe.revision"
        done
      }
      trap invalidate_changed_checkout EXIT
      sync_checkout . "$REF"
    )
  fi
else
  if [ -e "$HOME_DIR" ] && [ ! -d "$HOME_DIR/.git" ]; then
    die "$HOME_DIR already exists and is not a DankAttn git checkout. Set DANKATTN_HOME to another path."
  fi
  if [ -z "$REF" ]; then
    REF=$(latest_tag "$REPO") || die "Cannot read release tags."
    [ -n "$REF" ] || REF="main"
  fi
  say "Cloning DankAttn ($REF) into $HOME_DIR..."
  git clone --branch "$REF" --single-branch "$REPO" "$HOME_DIR"
fi

HOME_DIR=$(CDPATH= cd -P -- "$HOME_DIR" && pwd)
# Python environment: the tested versions in requirements.lock, verified by server/selfcheck.py
# (DANKATTN_DEPS=latest installs the newest versions requirements.txt allows, falling back to the lock)
mkdir -p "$HOME_DIR/build"
: > "$HOME_DIR/build/.setup-incomplete"
revision=$(git -C "$HOME_DIR" rev-parse --verify HEAD 2>/dev/null || true)
PYTHON="$PY" sh "$HOME_DIR/tools/setup_venv.sh" || die "Python environment setup failed (see above)."

if [ "$SKIP_BUILD" -eq 0 ]; then
  for engine in qwen4 inkling2 hy4 ernie55 nemochonk; do
    exe="$HOME_DIR/build/dankattn-$engine"
    if [ "$engine" = qwen4 ]; then exe="$HOME_DIR/build/dankattn"; fi
    if [ -n "$revision" ] && ! (cd "$HOME_DIR" && supports_target HEAD "$engine"); then
      warn "Skipping $engine (unavailable in this release)"
      continue
    fi
    say "Compiling $engine engine..."
    if grep -q -- '--auto' "$HOME_DIR/build.sh"; then
      sh "$HOME_DIR/build.sh" --auto "$engine"
    else
      sh "$HOME_DIR/build.sh" "$engine"
    fi
    [ -x "$exe" ] || die "Build did not produce $exe"
  done
else
  say "Skipping engine compilation (--skip-build)"
fi
if [ -n "$revision" ]; then
  [ "$(git -C "$HOME_DIR" rev-parse --verify HEAD)" = "$revision" ] || die "Checkout changed during installation. Retry install."
fi
rm -f "$HOME_DIR/build/.setup-incomplete"

# Install `dankattn` CLI symlink
chmod +x "$HOME_DIR/bin/dankattn"
mkdir -p "$BIN_DIR"
BIN_DIR=$(CDPATH= cd -P -- "$BIN_DIR" && pwd)
ln -sf "$HOME_DIR/bin/dankattn" "$BIN_DIR/dankattn"
say "Installed CLI: $BIN_DIR/dankattn -> $HOME_DIR/bin/dankattn"

# Check PATH
case ":${PATH:-}:" in
  *":$BIN_DIR:"*) PATH_OK=1 ;;
  *) PATH_OK=0 ;;
esac

echo ""
say "DankAttn is installed!"
if [ "$PATH_OK" -eq 0 ]; then
  warn "$BIN_DIR is not in your PATH yet. Add it with:"
  echo "  echo 'export PATH=\"$BIN_DIR:\$PATH\"' >> ~/.zshrc && source ~/.zshrc"
  echo ""
fi

echo "Next steps:"
echo "  1. Check your hardware & auto-sized profile:"
echo "       dankattn doctor"
echo "  2. Download Qwen4-35B-A3B (W4, runs on 32 GB+ Apple Silicon):"
echo "       dankattn pull qwen4-35b"
echo "  3. Start the OpenAI-compatible server (foreground, Ctrl-C to stop):"
echo "       dankattn run qwen4-35b"
echo "     Or run in the background:"
echo "       dankattn serve qwen4-35b start"
echo "       dankattn serve qwen4-35b smoke"
if [ "$RAM_GB" -ge 64 ]; then
  echo "     With ${RAM_GB} GB you can also run the Prime pack (closest to the original weights): qwen4-35b-prime"
fi
echo "  All models and what fits this Mac:  dankattn models"
if [ "$RAM_GB" -ge 96 ]; then
  echo ""
  echo "Your Mac has ${RAM_GB} GB unified memory — it can also run Hy4-flash (220B MoE):"
  echo "       dankattn pull hy4 && dankattn run hy4"
fi
}
main "$@"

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

say() { printf '\033[1;34m[dankattn]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[dankattn]\033[0m %s\n' "$*" >&2; }
die() { printf '\033[1;31m[dankattn]\033[0m %s\n' "$*" >&2; exit 1; }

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
  for cand in "${PYTHON:-}" python3 /opt/homebrew/bin/python3 /usr/local/bin/python3; do
    [ -n "$cand" ] || continue
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
        command -v "$cand"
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
  if [ -d "$HOME_DIR/.git" ] && { [ "$HOME_DIR" = "$HOME/.dankattn" ] || [ -n "${DANKATTN_HOME:-}" ]; }; then
    if [ -n "$(git -C "$HOME_DIR" status --porcelain 2>/dev/null || true)" ]; then
      warn "git update skipped (local uncommitted changes in $HOME_DIR)"
    else
      CUR_BRANCH="$(git -C "$HOME_DIR" symbolic-ref --short -q HEAD 2>/dev/null || true)"
      if [ -n "$REF" ]; then
        say "Updating repository to $REF..."
        if git -C "$HOME_DIR" ls-remote --exit-code --tags origin "refs/tags/$REF" >/dev/null 2>&1; then
          git -C "$HOME_DIR" fetch --force origin "refs/tags/$REF:refs/tags/$REF"
          git -C "$HOME_DIR" checkout --detach "$REF"
        else
          git -C "$HOME_DIR" fetch origin "refs/heads/$REF:refs/remotes/origin/$REF"
          if [ "$CUR_BRANCH" = "$REF" ]; then
            git -C "$HOME_DIR" merge --ff-only "origin/$REF"
          else
            git -C "$HOME_DIR" checkout -B "$REF" "origin/$REF"
          fi
        fi
      elif [ -n "$CUR_BRANCH" ]; then
        say "Updating repository ($CUR_BRANCH)..."
        git -C "$HOME_DIR" pull --ff-only || warn "git pull skipped (branch diverged from upstream)"
      else
        LATEST_TAG="$(git -C "$HOME_DIR" ls-remote --tags --refs --sort=-v:refname origin 'v*' 2>/dev/null | head -n 1 | sed 's|.*refs/tags/||' || true)"
        if [ -n "$LATEST_TAG" ]; then
          say "Updating repository to $LATEST_TAG..."
          git -C "$HOME_DIR" fetch --force origin "refs/tags/$LATEST_TAG:refs/tags/$LATEST_TAG"
          git -C "$HOME_DIR" checkout --detach "$LATEST_TAG"
        else
          say "Updating repository to main..."
          git -C "$HOME_DIR" fetch origin "refs/heads/main:refs/remotes/origin/main"
          git -C "$HOME_DIR" checkout --detach "origin/main"
        fi
      fi
    fi
  fi
else
  if [ -e "$HOME_DIR" ] && [ ! -d "$HOME_DIR/.git" ]; then
    die "$HOME_DIR already exists and is not a DankAttn git checkout. Set DANKATTN_HOME to another path."
  fi
  if [ -z "$REF" ]; then
    REF="$(git ls-remote --tags --refs --sort=-v:refname "$REPO" 'v*' 2>/dev/null | head -n 1 | sed 's|.*refs/tags/||' || true)"
    [ -n "$REF" ] || REF="main"
  fi
  say "Cloning DankAttn ($REF) into $HOME_DIR..."
  git clone --branch "$REF" --single-branch "$REPO" "$HOME_DIR"
fi

# Python environment: the tested versions in requirements.lock, verified by server/selfcheck.py
# (DANKATTN_DEPS=latest installs the newest versions requirements.txt allows, falling back to the lock)
PYTHON="$PY" sh "$HOME_DIR/tools/setup_venv.sh" || die "Python environment setup failed (see above)."

# Build Metal 4 engine binaries
if [ "$SKIP_BUILD" -eq 0 ]; then
  say "Compiling Qwen4-35B-A3B engine..."
  sh "$HOME_DIR/build.sh" qwen4
  say "Compiling Inkling-2-Mini engine..."
  sh "$HOME_DIR/inkling2/build_inkling2.sh"
  say "Compiling Hy4-flash engine..."
  sh "$HOME_DIR/hy4/build_hy4.sh"
  say "Compiling ERNIE-5.5-Flash engine..."
  sh "$HOME_DIR/ernie55/build_ernie55.sh"
else
  say "Skipping engine compilation (--skip-build)"
fi

# Install `dankattn` CLI symlink
chmod +x "$HOME_DIR/bin/dankattn"
mkdir -p "$BIN_DIR"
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

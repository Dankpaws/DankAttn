#!/bin/sh
# Deterministic production deploy helper for a Mac Studio serving tree (~/dankattn).
# Exports a clean git ref/tag, backs up current build + source files, compiles all engines,
# restarts :8344, verifies live chat + vision smoke, and automatically rolls back on failure.
#
# Usage (run on the Mac Studio):
#   sh tools/deploy_studio.sh <tag-or-branch-or-sha> [repo_url]
# Example:
#   sh tools/deploy_studio.sh v2026.12.06
set -eu

REF="${1:?usage: sh tools/deploy_studio.sh <tag-or-branch-or-sha> [repo_url]}"
REPO="${2:-https://github.com/Dankpaws/DankAttn.git}"
PROD_DIR="${PROD_DIR:-$HOME/dankattn}"
PACK="${QWEN4_PACK:-$HOME/qwen4-35b/pack-w4g64-cal-dh}"
PORT="${QWEN4_PORT:-8344}"
STAMP="$(date +%Y%m%d-%H%M%S)"
STAGE="${TMPDIR:-/tmp}/dankattn-deploy-$STAMP"
BACKUP="$HOME/dankattn-backup-$STAMP"

cleanup() { rm -rf "$STAGE"; }
trap cleanup EXIT

echo "== [1/5] Clean checkout of $REF from $REPO =="
git clone --depth 1 --branch "$REF" "$REPO" "$STAGE" 2>/dev/null || {
  git clone "$REPO" "$STAGE"
  git -C "$STAGE" checkout "$REF"
}
SHA="$(git -C "$STAGE" rev-parse --short HEAD)"
echo "checked out $REF ($SHA)"

echo "== [2/5] Backing up $PROD_DIR -> $BACKUP =="
mkdir -p "$BACKUP/build-before"
cp -p "$PROD_DIR"/build/dankattn* "$BACKUP/build-before/" 2>/dev/null || true
tar -cf "$BACKUP/src-before.tar" -C "$PROD_DIR" \
  --exclude='.venv' --exclude='build' --exclude='models' --exclude='*.log' --exclude='.git' .

rollback() {
  echo "!! DEPLOY FAILED — rolling back $PROD_DIR from $BACKUP !!" >&2
  sh "$PROD_DIR/server/qwen4_serve.sh" stop >/dev/null 2>&1 || true
  tar -xf "$BACKUP/src-before.tar" -C "$PROD_DIR"
  cp -p "$BACKUP"/build-before/* "$PROD_DIR/build/" 2>/dev/null || true
  QWEN4_PACK="$PACK" sh "$PROD_DIR/server/qwen4_serve.sh" start || true
  exit 1
}

echo "== [3/5] Syncing files and building all engines =="
rsync -a --exclude='.git' --exclude='.venv' --exclude='build' --exclude='models' "$STAGE/" "$PROD_DIR/"
(cd "$PROD_DIR" && sh build.sh all) || rollback

echo "== [4/5] Restarting production server on :$PORT =="
sh "$PROD_DIR/server/qwen4_serve.sh" stop >/dev/null 2>&1 || true
sleep 2
QWEN4_PACK="$PACK" QWEN4_PORT="$PORT" sh "$PROD_DIR/server/qwen4_serve.sh" start || rollback

echo "== [5/5] Verifying live chat + vision smoke =="
"$PROD_DIR/.venv/bin/python" "$PROD_DIR/tests/smoke_live.py" --base-url "http://127.0.0.1:$PORT" || rollback

echo "================================================================"
echo "DEPLOY SUCCEEDED: $REF ($SHA) live on :$PORT"
echo "Backup saved at: $BACKUP"
echo "================================================================"

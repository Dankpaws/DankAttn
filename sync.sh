#!/bin/sh
# Push the source tree to a remote Mac host and optionally run a command there.
# Usage: DANKATTN_HOST=user@host [DANKATTN_DIR=dankattn] [DANKATTN_SSH_OPTS="..."] sh sync.sh [cmd...]
set -e
: "${DANKATTN_HOST:?set DANKATTN_HOST=user@host}"
DIR="${DANKATTN_DIR:-dankattn}"
S="ssh ${DANKATTN_SSH_OPTS:-} -o ConnectTimeout=10"
cd "$(dirname "$0")"
marker=$(mktemp)
trap 'rm -f "$marker"' EXIT
# Dirty and non-Git checkouts need a distinct generation for every sync.
if rev=$(git rev-parse HEAD 2>/dev/null) && [ -z "$(git status --porcelain)" ]; then
  echo "$rev" > "$marker"
else
  echo "sync-$(basename "$marker")" > "$marker"
fi
rsync -a -e "$S" --exclude .git --exclude ref --exclude 'build/' --exclude '*.bin' --exclude '__pycache__/' \
  --exclude '/.venv*/' --exclude '/models/' --exclude '/pack/' --exclude '/pack-*/' --exclude '/pcache*/' \
  --exclude '.cache/' --exclude '.pytest_cache/' --exclude '*.log' --exclude '.source-revision' \
  ./ "$DANKATTN_HOST:$DIR/"
rsync -ac -e "$S" "$marker" "$DANKATTN_HOST:$DIR/.source-revision"
if [ $# -gt 0 ]; then
  $S "$DANKATTN_HOST" "cd ~/$DIR && $*"
fi

#!/usr/bin/env bash
# Pull and push GitHub, then copy the work to the private Google Drive folder.  ./sync.sh
# "rclone copy" only adds or updates files on Drive; it never deletes anything there.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
ok=0
git pull --rebase --autostash origin main || { echo "GIT PULL FAILED"; ok=1; }
git push origin main || { echo "GIT PUSH FAILED"; ok=1; }
RC="$HOME/.local/bin/rclone"
if "$RC" listremotes 2>/dev/null | grep -qx 'gdrive:'; then
  "$RC" copy . gdrive:crc_project --exclude '/data/**' --exclude '/data_extra/**' --exclude '/.venv-lite/**' --exclude '/handover/**' --exclude '/quick_results/**' --exclude '/quick_hybrid*/**' --exclude '/.git/**' \
    --exclude 'checkpoints/**' --exclude '__pycache__/**' --exclude '*.{pt,pth,tmp}' --exclude '/run.pid' \
    || { echo "DRIVE UPLOAD FAILED"; ok=1; }
  "$RC" copy "$HOME/.claude/projects/$(pwd | sed 's/[^A-Za-z0-9]/-/g')" gdrive:crc_project/claude_sessions \
    --include '*.jsonl' --include 'memory/**' --local-no-check-updated || { echo "SESSION UPLOAD FAILED"; ok=1; }
else
  echo "DRIVE NOT CONNECTED YET: nothing was uploaded."; ok=1
fi
[ $ok = 0 ] && echo "Synced: GitHub and Drive."
exit $ok

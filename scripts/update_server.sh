#!/usr/bin/env bash
# Update the server to the newest code and restart the app (no Docker; see DEPLOY_NO_DOCKER.md, step 9).
# A "git pull" alone changes the files on disk, but the running program stays the old one: this script always
# restarts it, and checks it came back.
#   scripts/update_server.sh            stops if a task is running or waiting for a browser
#   scripts/update_server.sh --force    updates anyway (running tasks stop)
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${WA_PORT:-8020}"
HEALTH="http://127.0.0.1:${PORT}/api/health"
SERVICE="${WA_SERVICE:-web-agent}"

busy=$(curl -fs --max-time 5 "$HEALTH" | .venv/bin/python -c \
  'import json, sys; l = json.load(sys.stdin).get("load") or {}; print(int(l.get("running", 0)) + int(l.get("waiting", 0)))' \
  2>/dev/null || echo 0)
if [ "$busy" != "0" ] && [ "${1:-}" != "--force" ]; then
  echo "$busy task(s) running or waiting. Try again later, or run: scripts/update_server.sh --force"
  exit 1
fi

old=$(git rev-parse --short HEAD)
git pull --ff-only
.venv/bin/pip install --quiet -r requirements.txt
sudo -n systemctl restart "$SERVICE" || {
  echo "Could not restart $SERVICE without a password: add the sudo rule (DEPLOY_NO_DOCKER.md, step 9)."
  exit 1
}

for _ in $(seq 1 45); do
  if curl -fs --max-time 2 "$HEALTH" > /dev/null; then
    echo "Updated $old -> $(git rev-parse --short HEAD). The app is running the new code."
    exit 0
  fi
  sleep 2
done
echo "The app did not come back after the restart. See: journalctl -u $SERVICE -n 50 --no-pager"
exit 1

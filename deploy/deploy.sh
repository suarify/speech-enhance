#!/usr/bin/env bash
set -euo pipefail
cd /opt/voicefixer
git pull --ff-only
node scripts/build-static.mjs --with-weights

# Restart the cloud API so it never runs stale Python after a deploy.
if ss -tlnp | grep -q ':8199'; then
  pid=$(ss -tlnp | grep ':8199' | sed -E 's/.*pid=([0-9]+).*/\1/' | head -1)
  kill "$pid" 2>/dev/null || true
  sleep 1
fi
setsid nohup .venv/bin/python server/py/server.py 8199 --api-only \
  > /var/log/speechenhance-api.log 2>&1 < /dev/null &
sleep 2
curl -s --max-time 5 http://127.0.0.1:8199/api/health >/dev/null && echo "api: up" || echo "api: FAILED"

echo "deployed $(git rev-parse --short HEAD) at $(date -Is)"

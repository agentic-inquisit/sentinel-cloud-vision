#!/bin/sh
# Runs at container start (nginx image runs /docker-entrypoint.d/*.sh).
# Writes the backend URLs the dashboard calls, so one image works locally and in the cloud.
set -eu

js_string() {  # print $1 as a JSON/JS string literal
    printf '"%s"' "$(printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g')"
}

cat > /usr/share/nginx/html/config.js <<EOF
window.SENTINEL_CONFIG = {
  userApi: $(js_string "${USER_API_URL:-http://localhost:8000}"),
  visionApi: $(js_string "${VISION_API_URL:-http://localhost:8001}"),
  adminUrl: $(js_string "${ADMIN_URL:-http://localhost:8002/docs}")
};
EOF
echo "sentinel: wrote config.js (userApi=${USER_API_URL:-default})"

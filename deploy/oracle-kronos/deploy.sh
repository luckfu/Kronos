#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
SSH_TARGET=${SSH_TARGET:-oracle4C24G}
REMOTE_STAGE=/tmp/kronos-web-release

release_dir=$(mktemp -d)
trap 'rm -rf "$release_dir"' EXIT

mkdir -p "$release_dir/webui/templates" "$release_dir/webui/static" "$release_dir/deploy"
cp "$PROJECT_DIR/webui/app.py" "$release_dir/webui/app.py"
cp "$PROJECT_DIR/webui/auth.py" "$release_dir/webui/auth.py"
cp "$PROJECT_DIR/webui/pwa.py" "$release_dir/webui/pwa.py"
cp "$PROJECT_DIR/webui/templates/index.html" "$release_dir/webui/templates/index.html"
cp "$PROJECT_DIR/webui/templates/daily_rankings.html" "$release_dir/webui/templates/daily_rankings.html"
cp "$PROJECT_DIR/webui/templates/login.html" "$release_dir/webui/templates/login.html"
cp "$PROJECT_DIR/webui/templates/offline.html" "$release_dir/webui/templates/offline.html"
cp "$PROJECT_DIR/webui/templates/_pwa_head.html" "$release_dir/webui/templates/_pwa_head.html"
cp "$PROJECT_DIR/webui/templates/_pwa_register.html" "$release_dir/webui/templates/_pwa_register.html"
cp "$PROJECT_DIR/webui/static/favicon.ico" "$release_dir/webui/static/favicon.ico"
cp "$PROJECT_DIR/webui/static/favicon-32.png" "$release_dir/webui/static/favicon-32.png"
cp "$PROJECT_DIR/webui/static/apple-touch-icon.png" "$release_dir/webui/static/apple-touch-icon.png"
cp "$PROJECT_DIR/webui/static/icon-192.png" "$release_dir/webui/static/icon-192.png"
cp "$PROJECT_DIR/webui/static/icon-512.png" "$release_dir/webui/static/icon-512.png"
cp "$PROJECT_DIR/webui/static/logo-64.png" "$release_dir/webui/static/logo-64.png"
cp "$PROJECT_DIR/webui/static/logo-128.png" "$release_dir/webui/static/logo-128.png"
cp "$PROJECT_DIR/webui/static/manifest.webmanifest" "$release_dir/webui/static/manifest.webmanifest"
cp "$PROJECT_DIR/webui/static/sw.js" "$release_dir/webui/static/sw.js"
cp "$PROJECT_DIR/webui/size_reference.json" "$release_dir/webui/size_reference.json"
cp "$PROJECT_DIR/webui/sector_vocabulary.json" "$release_dir/webui/sector_vocabulary.json"
cp "$PROJECT_DIR/webui/symbol_sector_map.json" "$release_dir/webui/symbol_sector_map.json"
cp "$PROJECT_DIR/webui/update_sector_mapping.py" "$release_dir/webui/update_sector_mapping.py"
cp "$SCRIPT_DIR/requirements.txt" "$release_dir/deploy/requirements.txt"
cp "$SCRIPT_DIR/prediction-requirements.txt" "$release_dir/deploy/prediction-requirements.txt"
cp "$SCRIPT_DIR/prediction_drill.py" "$release_dir/deploy/prediction_drill.py"
cp "$SCRIPT_DIR/v3_push_pull_drill.py" "$release_dir/deploy/v3_push_pull_drill.py"
cp "$SCRIPT_DIR/head_val_alpha1e4.npy" "$release_dir/deploy/head_val_alpha1e4.npy"
cp "$SCRIPT_DIR/daily_prediction_scheduler.sh" "$release_dir/deploy/daily_prediction_scheduler.sh"
cp "$SCRIPT_DIR/v3_daily_scheduler.sh" "$release_dir/deploy/v3_daily_scheduler.sh"
cp "$SCRIPT_DIR/kronos-web.service" "$release_dir/deploy/kronos-web.service"
cp "$SCRIPT_DIR/nginx-kronos-location.conf" "$release_dir/deploy/nginx-kronos-location.conf"

echo "Uploading lightweight Kronos gateway to $SSH_TARGET..."
ssh "$SSH_TARGET" "mkdir -p '$REMOTE_STAGE'"
rsync -az --delete "$release_dir/" "$SSH_TARGET:$REMOTE_STAGE/"

ssh "$SSH_TARGET" 'bash -s' <<'REMOTE_SCRIPT'
set -euo pipefail
stage=/tmp/kronos-web-release
root=/opt/kronos-web
stamp=$(date +%Y%m%d%H%M%S)
sudo mkdir -p "$root/webui/templates" "$root/webui/static" "$root/deploy" "$root/data/prediction_results" "$root/data/market_data_cache"
sudo chown opc:opc "$root"
sudo chown -R opc:opc "$root/data"
sudo install -o opc -g opc -m 0644 "$stage/webui/app.py" "$root/webui/app.py"
sudo install -o opc -g opc -m 0644 "$stage/webui/auth.py" "$root/webui/auth.py"
sudo install -o opc -g opc -m 0644 "$stage/webui/pwa.py" "$root/webui/pwa.py"
sudo rm -f "$root/webui/hermes_analysis.py"
sudo install -o opc -g opc -m 0644 "$stage/webui/templates/index.html" "$root/webui/templates/index.html"
sudo install -o opc -g opc -m 0644 "$stage/webui/templates/daily_rankings.html" "$root/webui/templates/daily_rankings.html"
sudo install -o opc -g opc -m 0644 "$stage/webui/templates/login.html" "$root/webui/templates/login.html"
sudo install -o opc -g opc -m 0644 "$stage/webui/templates/offline.html" "$root/webui/templates/offline.html"
sudo install -o opc -g opc -m 0644 "$stage/webui/templates/_pwa_head.html" "$root/webui/templates/_pwa_head.html"
sudo install -o opc -g opc -m 0644 "$stage/webui/templates/_pwa_register.html" "$root/webui/templates/_pwa_register.html"
sudo install -o opc -g opc -m 0644 "$stage/webui/static/favicon.ico" "$root/webui/static/favicon.ico"
sudo install -o opc -g opc -m 0644 "$stage/webui/static/favicon-32.png" "$root/webui/static/favicon-32.png"
sudo install -o opc -g opc -m 0644 "$stage/webui/static/apple-touch-icon.png" "$root/webui/static/apple-touch-icon.png"
sudo install -o opc -g opc -m 0644 "$stage/webui/static/icon-192.png" "$root/webui/static/icon-192.png"
sudo install -o opc -g opc -m 0644 "$stage/webui/static/icon-512.png" "$root/webui/static/icon-512.png"
sudo install -o opc -g opc -m 0644 "$stage/webui/static/logo-64.png" "$root/webui/static/logo-64.png"
sudo install -o opc -g opc -m 0644 "$stage/webui/static/logo-128.png" "$root/webui/static/logo-128.png"
sudo install -o opc -g opc -m 0644 "$stage/webui/static/manifest.webmanifest" "$root/webui/static/manifest.webmanifest"
sudo install -o opc -g opc -m 0644 "$stage/webui/static/sw.js" "$root/webui/static/sw.js"
sudo install -o opc -g opc -m 0644 "$stage/webui/size_reference.json" "$root/webui/size_reference.json"
sudo install -o opc -g opc -m 0644 "$stage/webui/sector_vocabulary.json" "$root/webui/sector_vocabulary.json"
sudo install -o opc -g opc -m 0755 "$stage/webui/update_sector_mapping.py" "$root/webui/update_sector_mapping.py"
if [[ ! -f "$root/webui/symbol_sector_map.json" ]]; then
  sudo install -o opc -g opc -m 0644 "$stage/webui/symbol_sector_map.json" "$root/webui/symbol_sector_map.json"
fi
if [[ -f "$root/webui/sector_reference.json" ]]; then
  sudo mv "$root/webui/sector_reference.json" "$root/data/sector_reference.legacy.$stamp.json"
fi
sudo install -o opc -g opc -m 0644 "$stage/deploy/requirements.txt" "$root/deploy/requirements.txt"
sudo install -o opc -g opc -m 0644 "$stage/deploy/prediction-requirements.txt" "$root/deploy/prediction-requirements.txt"
sudo install -o opc -g opc -m 0755 "$stage/deploy/prediction_drill.py" "$root/deploy/prediction_drill.py"
sudo install -o opc -g opc -m 0755 "$stage/deploy/v3_push_pull_drill.py" "$root/deploy/v3_push_pull_drill.py"
sudo install -o opc -g opc -m 0644 "$stage/deploy/head_val_alpha1e4.npy" "$root/deploy/head_val_alpha1e4.npy"
sudo install -o opc -g opc -m 0755 "$stage/deploy/daily_prediction_scheduler.sh" "$root/deploy/daily_prediction_scheduler.sh"
sudo install -o opc -g opc -m 0755 "$stage/deploy/v3_daily_scheduler.sh" "$root/deploy/v3_daily_scheduler.sh"
if [[ ! -x "$root/.venv/bin/python" ]]; then python3 -m venv "$root/.venv"; fi
"$root/.venv/bin/python" -m pip install --no-cache-dir --upgrade pip
"$root/.venv/bin/python" -m pip install --no-cache-dir -r "$root/deploy/requirements.txt"
env_file=/opt/kronos-web/data/kronos-web.env
if [[ ! -f "$env_file" ]] || ! sudo grep -q '^KRONOS_SECRET_KEY=' "$env_file"; then
  secret=$("$root/.venv/bin/python" -c 'import secrets; print(secrets.token_hex(32))')
  tmp_env=$(mktemp)
  if [[ -f "$env_file" ]]; then sudo cat "$env_file" > "$tmp_env"; fi
  printf 'KRONOS_SECRET_KEY=%s\n' "$secret" >> "$tmp_env"
  sudo install -o opc -g opc -m 0600 "$tmp_env" "$env_file"
  rm -f "$tmp_env"
  unset secret
fi
htpasswd=/etc/nginx/.htpasswd_clawd
if [[ -f "$htpasswd" ]] && [[ ! -r "$htpasswd" ]]; then
  sudo setfacl -m u:opc:r "$htpasswd" || sudo chmod a+r "$htpasswd" || true
fi
if [[ -f /etc/systemd/system/kronos-web.service ]]; then
  sudo cp -a /etc/systemd/system/kronos-web.service "/etc/systemd/system/kronos-web.service.bak.$stamp"
fi
sudo install -m 0644 "$stage/deploy/kronos-web.service" /etc/systemd/system/kronos-web.service
nginx_config=/etc/nginx/default.d/kronos.conf
nginx_backup=
if [[ -f "$nginx_config" ]]; then
  nginx_backup="$nginx_config.bak.$stamp"
  sudo cp -a "$nginx_config" "$nginx_backup"
fi
sudo install -m 0644 "$stage/deploy/nginx-kronos-location.conf" "$nginx_config"
if ! sudo nginx -t; then
  if [[ -n "$nginx_backup" ]]; then sudo cp -a "$nginx_backup" "$nginx_config"; else sudo rm -f "$nginx_config"; fi
  sudo nginx -t || true
  echo "Nginx validation failed; previous Kronos location was restored." >&2
  exit 1
fi
sudo systemctl daemon-reload
sudo systemctl enable --now kronos-web
sudo systemctl restart kronos-web
sudo systemctl reload nginx
for attempt in 1 2 3 4 5; do
  if curl -fsS http://127.0.0.1:7072/health \
    && curl -fsS -o /dev/null http://127.0.0.1:7072/favicon.ico \
    && curl -fsS -o /dev/null http://127.0.0.1:7072/static/favicon.ico \
    && curl -fsS -o /dev/null http://127.0.0.1:7072/sw.js \
    && curl -fsS -o /dev/null http://127.0.0.1:7072/manifest.webmanifest \
    && curl -fsS -o /dev/null http://127.0.0.1:7072/offline; then
    printf '\n'
    # Site-root /favicon.ico is served by nginx from the same static file.
    curl -fsS -o /dev/null http://127.0.0.1/favicon.ico || true
    curl -fsS -o /dev/null http://127.0.0.1/kronos/static/favicon.ico || true
    curl -fsS -o /dev/null http://127.0.0.1/kronos/sw.js || true
    curl -fsS -o /dev/null http://127.0.0.1/kronos/manifest.webmanifest || true
    exit 0
  fi
  sleep 2
done
sudo journalctl -u kronos-web -n 80 --no-pager
exit 1
REMOTE_SCRIPT

echo "Deployment complete: https://allmoneybymehold.com/kronos/"

#!/usr/bin/env bash
# Build and publish the checked-out tag on the VPS. Run by deploy-trigger after a tag push:
#
#   /usr/local/bin/deploy-trigger scanner   (checks out the tag in /opt/stacks/scanner/src, runs this)
#
# The model bundle and thumbnails come from the VPS DVC store (/opt/stacks/scanner/dvc-store), filled
# from the Mac with deploy/push-artifacts.sh. Node and Python run in containers; the host only needs
# Docker and rsync. Checkout, store and www share one parent so hard links work inside one mount.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
DIR="${DEPLOY_DIR:-/opt/stacks/scanner/www}"
KEEP="${DEPLOY_KEEP:-3}"
DRY=""
NODE_IMAGE="node:26-alpine"
PY_IMAGE="python:3.15-alpine"
STORE="${DVC_STORE:-/opt/stacks/scanner/dvc-store}"
STACK="${STACK_DIR:-/opt/stacks/scanner}"
USER_ARGS=(-u "$(id -u):$(id -g)" -e HOME=/tmp)

cd "$REPO"
TAG="$(git describe --tags --exact-match 2>/dev/null || git rev-parse --short HEAD)"

echo "== artifacts"
# Hard-link the bundle and thumbnails named by the .dvc pointers out of the store (no DVC needed).
ROOT="$(dirname "$REPO")"   # one mount holding both the checkout and the store
docker run --rm "${USER_ARGS[@]}" -v "$ROOT:$ROOT" -w "$REPO" "$PY_IMAGE" \
  python deploy/checkout-artifacts.py "$STORE" web/public/bundle.dvc datasets/reference-thumbnails.dvc
BUNDLE=$(sed -n 's/^ *"version": *"\([^"]*\)".*/\1/p' web/public/bundle/manifest.json | head -n 1)
RELEASE="$(date -u +%Y%m%d-%H%M%S)-$TAG-${BUNDLE:0:8}"

echo "== build $RELEASE"
docker run --rm "${USER_ARGS[@]}" -e npm_config_cache=/tmp/.npm -e APP_VERSION="$TAG" -v "$REPO:$REPO" -w "$REPO/web" "$NODE_IMAGE" \
  sh -c "npm ci --no-audit --no-fund && npm run build"

echo "== publish"
at() { sh -c "$1"; }
DEST=""
source "$REPO/deploy/release.sh"
publish_release web/dist datasets/reference-thumbnails "$RELEASE"
echo "live: $RELEASE (bundle $BUNDLE)"

echo "== stack"
# The compose project runs from $STACK, a copy of deploy/scanner. Files are rewritten in place:
# the containers bind-mount single files, and a replaced file would leave them on the old one.
CHANGED="$(rsync -rc --inplace --itemize-changes deploy/scanner/ "$STACK/" | awk '{print $2}')"
cd "$STACK"
# The price service runs as nobody and owns its data; Docker would create a missing mount as root.
if [ ! -d prices/public ]; then
  docker run --rm -v "$STACK:$STACK" -w "$STACK" "$PY_IMAGE" install -d -o 65534 -g 65534 prices prices/public
fi
docker compose pull -q          # also refreshes unchanged tags (base image security fixes)
docker compose up -d --remove-orphans
if grep -qx 'Caddyfile' <<<"$CHANGED"; then
  docker compose restart scanner   # its admin API is off, so `caddy reload` cannot work
fi
if grep -q '^upload-service/' <<<"$CHANGED"; then
  docker compose restart uploads
fi
if grep -q '^price-service/' <<<"$CHANGED"; then
  docker compose restart prices
fi
docker compose ps --format '{{.Service}}: {{.Image}} ({{.Status}})'

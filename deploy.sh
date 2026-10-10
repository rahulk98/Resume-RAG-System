#!/usr/bin/env bash
#
# Reindex -> build+push image -> deploy to personal-box, in one shot.
#
# Pulls the latest documents from the canonical source, rebuilds the local
# vector index, builds a linux/amd64 image, pushes it to Docker Hub with a
# unique timestamped tag, and restarts the rag service in the /opt/web compose
# stack on personal-box (secrets live in /opt/web/rag.env there). Safe to
# re-run; each run produces a new image tag.
#
# Usage:  ./deploy.sh
#
set -euo pipefail

# --- config ---------------------------------------------------------------
HOST="personal-box"
STACK="/opt/web"
URL="https://rag.rahulkrishnan.me"
IMAGE_REPO="rahulk98/resume-rag-system"
DOCS_SRC="$HOME/Job Applications/Personal Details"   # canonical, latest info
BUILDER="rag-builder"
TAG="v$(date +%Y-%m-%d-%H%M)"
IMAGE="docker.io/${IMAGE_REPO}:${TAG}"

cd "$(dirname "$0")"

# --- 0/6 pre-checks -------------------------------------------------------
echo "==> 0/6 Pre-checks"
# The box must be reachable and already hold the runtime secrets.
if ! ssh "$HOST" "grep -q '^OPENROUTER_API_KEY=' $STACK/rag.env"; then
  echo "ERROR: $HOST:$STACK/rag.env is missing or has no OPENROUTER_API_KEY."
  exit 1
fi

# --- 1/6 docs source ------------------------------------------------------
# docs/ is a symlink to the canonical source ($DOCS_SRC), so it always holds
# the latest content. Just confirm it resolves and is non-empty.
echo "==> 1/6 Docs source -> $(readlink docs 2>/dev/null || echo 'docs (not a symlink)')"
if [ ! -e docs ] || [ -z "$(ls -A docs/ 2>/dev/null)" ]; then
  echo "ERROR: docs/ is missing or empty (broken symlink?). Expected -> $DOCS_SRC"
  exit 1
fi

# --- 2/6 rebuild + validate index (local embeddings, offline, no key) -----
echo "==> 2/6 Rebuild + validate index"
uv run python build_index.py
uv run python check_index.py   # exits non-zero if index dims != embedding model

# --- 3/6 docker daemon ----------------------------------------------------
echo "==> 3/6 Ensure Docker daemon (colima) is up"
colima start >/dev/null 2>&1 || true
docker info >/dev/null 2>&1 || { echo "ERROR: Docker daemon not available"; exit 1; }

# --- 4/6 buildx builder ---------------------------------------------------
echo "==> 4/6 Ensure buildx builder"
docker buildx inspect "$BUILDER" >/dev/null 2>&1 || \
  docker buildx create --name "$BUILDER" --driver docker-container --bootstrap >/dev/null

# --- 5/6 build + push (amd64, Docker v2 manifest) -------------------------
echo "==> 5/6 Build + push: $IMAGE"
docker buildx build --builder "$BUILDER" --platform linux/amd64 \
  --provenance=false --sbom=false \
  --output "type=image,name=${IMAGE_REPO}:${TAG},oci-mediatypes=false,push=true" \
  -f DOCKERFILE .
echo "    manifest: $(docker buildx imagetools inspect "${IMAGE_REPO}:${TAG}" | grep -i MediaType | head -1)"

# --- 6/6 deploy -----------------------------------------------------------
echo "==> 6/6 Deploy to $HOST"
ssh "$HOST" "cd $STACK && sed -i 's/^RAG_TAG=.*/RAG_TAG=${TAG}/' .env && docker compose pull -q rag && docker compose up -d rag"
echo "Deployed: $IMAGE"

# --- smoke test -----------------------------------------------------------
echo "==> Smoke test /health"
for _ in $(seq 1 30); do
  curl -fsS "$URL/health" 2>/dev/null && { echo "  <- OK"; exit 0; }
  sleep 2
done
echo "  <- health check FAILED"; exit 1

#!/usr/bin/env bash
#
# Reindex -> build+push image -> deploy to Cloud Run, in one shot.
#
# Pulls the latest documents from the canonical source, rebuilds the local
# vector index, builds a linux/amd64 image (Cloud Run compatible), pushes it to
# Docker Hub with a unique timestamped tag, and redeploys the Cloud Run service
# with the correct secrets. Safe to re-run; each run produces a new image tag.
#
# Usage:  ./deploy.sh
#
set -euo pipefail

# --- config ---------------------------------------------------------------
PROJECT="gen-lang-client-0523095196"
REGION="europe-west1"
SERVICE="resume-rag-system"
IMAGE_REPO="rahulk98/resume-rag-system"
DOCS_SRC="$HOME/Job Applications/Personal Details"   # canonical, latest info
BUILDER="rag-builder"
RUNTIME_SA="312008307798-compute@developer.gserviceaccount.com"
TAG="v$(date +%Y-%m-%d-%H%M)"
IMAGE="docker.io/${IMAGE_REPO}:${TAG}"

cd "$(dirname "$0")"

# --- 0/6 pre-checks -------------------------------------------------------
echo "==> 0/6 Pre-checks"
# The OpenRouter secret must already hold the key, or the deploy will fail.
if ! gcloud secrets versions list OPENROUTER_API_KEY --project="$PROJECT" \
      --format="value(name)" 2>/dev/null | grep -q .; then
  echo "ERROR: secret OPENROUTER_API_KEY has no enabled version. Add the key first:"
  echo "  https://console.cloud.google.com/security/secret-manager/secret/OPENROUTER_API_KEY/versions?project=${PROJECT}"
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

# --- 5/6 build + push (amd64, Docker v2 manifest for Cloud Run) ------------
echo "==> 5/6 Build + push: $IMAGE"
docker buildx build --builder "$BUILDER" --platform linux/amd64 \
  --provenance=false --sbom=false \
  --output "type=image,name=${IMAGE_REPO}:${TAG},oci-mediatypes=false,push=true" \
  -f DOCKERFILE .
echo "    manifest: $(docker buildx imagetools inspect "${IMAGE_REPO}:${TAG}" | grep -i MediaType | head -1)"

# --- 6/6 deploy -----------------------------------------------------------
echo "==> 6/6 Deploy to Cloud Run"
# Grant the runtime SA read access to the OpenRouter secret (idempotent).
gcloud secrets add-iam-policy-binding OPENROUTER_API_KEY \
  --project="$PROJECT" --member="serviceAccount:${RUNTIME_SA}" \
  --role="roles/secretmanager.secretAccessor" >/dev/null 2>&1 || true

gcloud run deploy "$SERVICE" \
  --project="$PROJECT" --region="$REGION" \
  --image="$IMAGE" \
  --memory=2Gi --cpu=4 \
  --set-env-vars="ONNX_THREADS=4" \
  --set-secrets="OPENROUTER_API_KEY=OPENROUTER_API_KEY:latest,SHEETS_JSON_KEY=sheet-json-key:latest" \
  --quiet

URL=$(gcloud run services describe "$SERVICE" --project="$PROJECT" --region="$REGION" \
        --format="value(status.url)")
echo "Deployed: $IMAGE"
echo "URL:      $URL"

# --- smoke test -----------------------------------------------------------
echo "==> Smoke test /health"
curl -fsS "$URL/health" && echo "  <- OK" || echo "  <- health check FAILED"

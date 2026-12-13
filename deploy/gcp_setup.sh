#!/usr/bin/env bash
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-}"
REGION="${REGION:-asia-east1}"
GCS_BUCKET="${GCS_BUCKET:-}"
AR_REPO="${AR_REPO:-stockpulse}"
IMAGE_NAME="${IMAGE_NAME:-stockpulse}"
IMAGE_TAG="${IMAGE_TAG:-latest}"

usage() {
  cat <<EOF
Usage: PROJECT_ID=<gcp-project> GCS_BUCKET=<gcs-bucket> [options] $0

Required environment variables:
  PROJECT_ID       GCP project ID
  GCS_BUCKET       GCS bucket name for configs, journal, and model artifacts

Optional environment variables:
  REGION           GCP region (default: asia-east1)
  AR_REPO          Artifact Registry repository name (default: stockpulse)
  IMAGE_NAME       Container image name (default: stockpulse)
  IMAGE_TAG        Container image tag (default: latest)
  SERVICE_ACCOUNT  Cloud Run Job runtime service account email
  SCHEDULER_SA     Cloud Scheduler OAuth service account email
EOF
}

if [[ -z "${PROJECT_ID}" || -z "${GCS_BUCKET}" ]]; then
  echo "Error: PROJECT_ID and GCS_BUCKET must be set." >&2
  usage >&2
  exit 1
fi

SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-stockpulse-runner@${PROJECT_ID}.iam.gserviceaccount.com}"
SCHEDULER_SA="${SCHEDULER_SA:-stockpulse-scheduler@${PROJECT_ID}.iam.gserviceaccount.com}"
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/${IMAGE_NAME}:${IMAGE_TAG}"

echo "==> Configuring GCP project: ${PROJECT_ID} (${REGION})"
gcloud config set project "${PROJECT_ID}" >/dev/null

echo "==> Enabling required GCP APIs..."
gcloud services enable \
  run.googleapis.com \
  cloudscheduler.googleapis.com \
  artifactregistry.googleapis.com \
  secretmanager.googleapis.com \
  cloudbuild.googleapis.com

echo "==> Ensuring Artifact Registry repository '${AR_REPO}' exists..."
if ! gcloud artifacts repositories describe "${AR_REPO}" --location="${REGION}" >/dev/null 2>&1; then
  gcloud artifacts repositories create "${AR_REPO}" \
    --repository-format=docker \
    --location="${REGION}" \
    --description="StockPulse container images"
fi

echo "==> Building and pushing container image: ${IMAGE_URI}"
gcloud builds submit --tag "${IMAGE_URI}" .

ensure_service_account() {
  local sa_email="$1"
  local display_name="$2"
  local sa_name="${sa_email%@*}"
  if ! gcloud iam service-accounts describe "${sa_email}" >/dev/null 2>&1; then
    gcloud iam service-accounts create "${sa_name}" --display-name="${display_name}"
  fi
}

echo "==> Ensuring service accounts exist..."
ensure_service_account "${SERVICE_ACCOUNT}" "StockPulse Cloud Run Job Runner"
ensure_service_account "${SCHEDULER_SA}" "StockPulse Cloud Scheduler Invoker"

echo "==> Ensuring Secret Manager secrets exist (no hardcoded values)..."
for secret_name in GEMINI_API_KEY DISCORD_WEBHOOK_URL FINMIND_TOKEN; do
  if ! gcloud secrets describe "${secret_name}" >/dev/null 2>&1; then
    gcloud secrets create "${secret_name}" --replication-policy="automatic"
    echo "Created empty secret '${secret_name}'. Add a version via: gcloud secrets versions add ${secret_name} --data-file=-"
  fi
  gcloud secrets add-iam-policy-binding "${secret_name}" \
    --member="serviceAccount:${SERVICE_ACCOUNT}" \
    --role="roles/secretmanager.secretAccessor" >/dev/null
done

gcloud storage buckets add-iam-policy-binding "gs://${GCS_BUCKET}" \
  --member="serviceAccount:${SERVICE_ACCOUNT}" \
  --role="roles/storage.objectAdmin" >/dev/null 2>&1 || true

gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SCHEDULER_SA}" \
  --role="roles/run.invoker" >/dev/null

deploy_job() {
  local job_name="$1"
  local market="$2"
  local env_vars="STOCKPULSE_STORAGE_BACKEND=gcs,STOCKPULSE_GCS_BUCKET=${GCS_BUCKET}"
  local secrets="GEMINI_API_KEY=GEMINI_API_KEY:latest,STOCKPULSE_DISCORD_WEBHOOK_URL=DISCORD_WEBHOOK_URL:latest,STOCKPULSE_FINMIND_TOKEN=FINMIND_TOKEN:latest"

  echo "==> Deploying Cloud Run Job '${job_name}' (market=${market})..."
  if gcloud run jobs describe "${job_name}" --region="${REGION}" >/dev/null 2>&1; then
    gcloud run jobs update "${job_name}" \
      --region="${REGION}" \
      --image="${IMAGE_URI}" \
      --service-account="${SERVICE_ACCOUNT}" \
      --args="run,--market,${market}" \
      --set-env-vars="${env_vars}" \
      --set-secrets="${secrets}" \
      --memory="1Gi" \
      --cpu="1" \
      --task-timeout="600s" \
      --max-retries="1"
  else
    gcloud run jobs create "${job_name}" \
      --region="${REGION}" \
      --image="${IMAGE_URI}" \
      --service-account="${SERVICE_ACCOUNT}" \
      --args="run,--market,${market}" \
      --set-env-vars="${env_vars}" \
      --set-secrets="${secrets}" \
      --memory="1Gi" \
      --cpu="1" \
      --task-timeout="600s" \
      --max-retries="1"
  fi
}

deploy_scheduler() {
  local trigger_name="$1"
  local job_name="$2"
  local cron_expr="$3"
  local time_zone="$4"
  local uri="https://${REGION}-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/${PROJECT_ID}/jobs/${job_name}:run"

  echo "==> Configuring Cloud Scheduler '${trigger_name}' (${cron_expr} ${time_zone})..."
  if gcloud scheduler jobs describe "${trigger_name}" --location="${REGION}" >/dev/null 2>&1; then
    gcloud scheduler jobs update http "${trigger_name}" \
      --location="${REGION}" \
      --schedule="${cron_expr}" \
      --time-zone="${time_zone}" \
      --uri="${uri}" \
      --http-method="POST" \
      --oauth-service-account-email="${SCHEDULER_SA}"
  else
    gcloud scheduler jobs create http "${trigger_name}" \
      --location="${REGION}" \
      --schedule="${cron_expr}" \
      --time-zone="${time_zone}" \
      --uri="${uri}" \
      --http-method="POST" \
      --oauth-service-account-email="${SCHEDULER_SA}"
  fi
}

deploy_job "stockpulse-tw" "tw"
deploy_job "stockpulse-us" "us"

# TW Post-Open Window: 10:00 Asia/Taipei, Mon-Fri
deploy_scheduler "stockpulse-tw-trigger" "stockpulse-tw" "0 10 * * 1-5" "Asia/Taipei"
# US Post-Open Window: 10:30 America/New_York (handles US DST automatically), Mon-Fri
deploy_scheduler "stockpulse-us-trigger" "stockpulse-us" "30 10 * * 1-5" "America/New_York"

echo "==> GCP deployment setup complete."

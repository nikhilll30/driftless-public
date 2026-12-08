#!/usr/bin/env bash
# One-time Google Cloud setup for the Cloud Run deploy workflow. Run in Cloud Shell.
# Creates a project, links a billing account (BILLING=... or the first open one), enables APIs, a data bucket,
# a deployer service account and keyless GitHub OIDC (Workload Identity Federation).
set -euo pipefail
REPO=nikhilll30/driftless
REGION=us-central1
PROJECT=${PROJECT:-driftless-$(date +%s | tail -c 7)}
gcloud projects create "$PROJECT" --name=driftless
BILLING=${BILLING:-$(gcloud billing accounts list --filter='open=true' --format='value(name)' --limit=1)}
BILLING=${BILLING#billingAccounts/}
gcloud billing projects link "$PROJECT" --billing-account="$BILLING"
gcloud config set project "$PROJECT"
NUM=$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  iamcredentials.googleapis.com sts.googleapis.com storage.googleapis.com compute.googleapis.com
sleep 30  # let the default compute service account appear
BUCKET="$PROJECT-data"
gcloud storage buckets create "gs://$BUCKET" --location="$REGION" --uniform-bucket-level-access
RUNTIME="$NUM-compute@developer.gserviceaccount.com"
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member="serviceAccount:$RUNTIME" --role=roles/storage.objectAdmin
for role in run.builder storage.objectViewer artifactregistry.writer logging.logWriter; do
  gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$RUNTIME" --role="roles/$role" --condition=None -q >/dev/null
done
gcloud iam service-accounts create deployer --display-name="GitHub deployer"
SA="deployer@$PROJECT.iam.gserviceaccount.com"
sleep 15  # IAM propagation
for role in run.admin cloudbuild.builds.editor artifactregistry.admin storage.admin iam.serviceAccountUser serviceusage.serviceUsageConsumer; do
  gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$SA" --role="roles/$role" --condition=None -q >/dev/null
done
gcloud iam workload-identity-pools create github --location=global --display-name=GitHub
gcloud iam workload-identity-pools providers create-oidc github --location=global --workload-identity-pool=github \
  --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping=google.subject=assertion.sub,attribute.repository=assertion.repository \
  --attribute-condition="assertion.repository=='$REPO'"
gcloud iam service-accounts add-iam-policy-binding "$SA" --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/projects/$NUM/locations/global/workloadIdentityPools/github/attribute.repository/$REPO"
echo
echo "GCP_PROJECT_ID=$PROJECT"
echo "GCP_WIF_PROVIDER=projects/$NUM/locations/global/workloadIdentityPools/github/providers/github"
echo "GCP_DEPLOY_SA=$SA"
echo "GCP_DATA_BUCKET=$BUCKET"

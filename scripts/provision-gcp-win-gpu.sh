#!/usr/bin/env bash
# Provision a Google Cloud Compute Engine Windows Server 2022 + NVIDIA L4 (24 GB) VM
# (g2-standard-8: 8 vCPU, 32 GB RAM, 1x NVIDIA L4 24 GB) for testing Aristo on Windows.
#
# Usage:
#   bash scripts/provision-gcp-win-gpu.sh --project <PROJECT_ID> [--zone europe-west4-a] [--spot]
#   bash scripts/provision-gcp-win-gpu.sh --project <PROJECT_ID> --delete

set -euo pipefail

PROJECT=""
ZONE="europe-west4-a"
NAME="aristo-win-gpu-test"
DISK_GB="120"
SPOT="false"
DELETE="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project) PROJECT="$2"; shift 2 ;;
    --zone)    ZONE="$2"; shift 2 ;;
    --name)    NAME="$2"; shift 2 ;;
    --disk)    DISK_GB="$2"; shift 2 ;;
    --spot)    SPOT="true"; shift ;;
    --delete)  DELETE="true"; shift ;;
    -h|--help)
      echo "Usage: bash scripts/provision-gcp-win-gpu.sh --project <PROJECT_ID> [--zone europe-west4-a] [--spot] [--delete]"
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$PROJECT" ]]; then
  PROJECT="$(gcloud config get-value project 2>/dev/null || true)"
fi
if [[ -z "$PROJECT" || "$PROJECT" == "(unset)" ]]; then
  echo "ERROR: Pass --project <GCP_PROJECT_ID> or set default gcloud project." >&2
  exit 1
fi

if [[ "$DELETE" == "true" ]]; then
  echo "==> Deleting VM $NAME in $ZONE (project: $PROJECT)..."
  gcloud compute instances delete "$NAME" --project="$PROJECT" --zone="$ZONE" --quiet
  exit 0
fi

EXTRA_FLAGS=()
if [[ "$SPOT" == "true" ]]; then
  EXTRA_FLAGS+=(--provisioning-model=SPOT --instance-termination-action=STOP)
fi

echo "==> Creating Windows Server 2022 + NVIDIA L4 (24 GB) VM '$NAME' in $ZONE..."
CLOUDSDK_CORE_INTERACTIVE_UX_STYLE=OFF gcloud compute instances create "$NAME" \
  --project="$PROJECT" \
  --billing-project="$PROJECT" \
  --zone="$ZONE" \
  --machine-type=g2-standard-8 \
  --maintenance-policy=TERMINATE \
  --image-family=windows-2022 \
  --image-project=windows-cloud \
  --boot-disk-size="${DISK_GB}GB" \
  --boot-disk-type=pd-ssd \
  --quiet \
  "${EXTRA_FLAGS[@]}"

echo "==> Waiting for Windows guest agent and generating RDP password..."
CLOUDSDK_CORE_INTERACTIVE_UX_STYLE=OFF gcloud compute reset-windows-password "$NAME" \
  --project="$PROJECT" \
  --billing-project="$PROJECT" \
  --zone="$ZONE" \
  --user=aristo \
  --quiet

EXTERNAL_IP="$(gcloud compute instances describe "$NAME" --project="$PROJECT" --zone="$ZONE" --format='get(networkInterfaces[0].accessConfigs[0].natIP)')"
echo ""
echo "============================================================"
echo "RDP Address: ${EXTERNAL_IP}:3389 (user: aristo)"
echo "After RDP login, run in PowerShell:"
echo "  winget install -e --id Git.Git; winget install -e --id OpenJS.NodeJS.LTS"
echo "  git clone https://github.com/dganos/afchat.git C:\\afchat"
echo "  cd C:\\afchat"
echo "  powershell -ExecutionPolicy Bypass -File scripts\\setup-win-a5000-test-env.ps1 -Verify"
echo "Delete when finished:"
echo "  bash scripts/provision-gcp-win-gpu.sh --project $PROJECT --zone $ZONE --delete"
echo "============================================================"

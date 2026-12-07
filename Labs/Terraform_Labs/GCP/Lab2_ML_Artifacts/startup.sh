#!/bin/bash
# Runs as root on every boot. Terraform fills in the bucket and object
# names via templatefile() before sending this script to the VM.
set -uo pipefail

BUCKET="${bucket}"
OBJECT="${object}"
DEST=/opt/model

mkdir -p "$DEST"

# A new IAM grant can take a minute to take effect, so retry the download.
for i in 1 2 3 4 5 6 7 8 9 10; do
  if gcloud storage cp "gs://$BUCKET/$OBJECT" "$DEST/"; then
    echo "model-download: OK gs://$BUCKET/$OBJECT -> $DEST"
    exit 0
  fi
  echo "model-download: attempt $i failed, retrying in 15s"
  sleep 15
done

echo "model-download: FAILED after 10 attempts"
exit 1

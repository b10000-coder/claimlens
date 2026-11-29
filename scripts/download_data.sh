#!/usr/bin/env bash
# Download raw datasets into data/raw/. Safe to re-run.
set -euo pipefail

RAW=data/raw
mkdir -p "$RAW"

# SciFact
if [ ! -d "$RAW/scifact" ]; then
  echo "Downloading SciFact..."
  mkdir -p "$RAW/scifact"
  curl -sL https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz \
    | tar -xz -C "$RAW/scifact" --strip-components=1
else
  echo "SciFact already present, skipping."
fi

# HealthVer
if [ ! -d "$RAW/healthver" ]; then
  echo "Downloading HealthVer..."
  git clone --depth 1 https://github.com/sarrouti/HealthVer.git "$RAW/healthver"
else
  echo "HealthVer already present, skipping."
fi

echo "Done."

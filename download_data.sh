#!/usr/bin/env bash
# Download PhysioNet sleep-accel v1.0.0 (ODC-By) and verify checksums.
set -euo pipefail
BASE="https://physionet.org/files/sleep-accel/1.0.0"
mkdir -p data_raw && cd data_raw
curl -sSL "$BASE/SHA256SUMS.txt?download" -o SHA256SUMS.txt
curl -sSL "$BASE/LICENSE.txt?download" -o LICENSE.txt
mkdir -p heart_rate labels motion
grep -E " (heart_rate|labels|motion)/" SHA256SUMS.txt | awk '{print $2}' | \
  xargs -P 8 -I{} curl -sSL --retry 3 "$BASE/{}?download" -o {}
grep -E " (heart_rate|labels|motion)/" SHA256SUMS.txt | sha256sum -c --quiet && echo "All files verified."

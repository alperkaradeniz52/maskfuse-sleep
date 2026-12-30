#!/usr/bin/env bash
# Headband signals, labels and participant table of BOAS (OpenNeuro ds005555, CC0). No account is needed.
# Usage: bash scripts/download_data.sh [target]        everything needed for training
#        bash scripts/download_data.sh [target] labels only the files needed by the evaluation scripts
set -euo pipefail
target="${1:-boas}"
filters=(--exclude "*" --include "*psg_events.tsv" --include "*headband_events.tsv" --include "*headband_channels.tsv" --include "participants.tsv")
[ "${2:-all}" = "labels" ] || filters+=(--include "*headband_eeg.edf")
aws s3 sync --no-sign-request --only-show-errors s3://openneuro.org/ds005555 "$target" "${filters[@]}"

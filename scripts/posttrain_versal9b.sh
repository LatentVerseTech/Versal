#!/usr/bin/env bash
# Post-training launcher for Versal-9B (compact 38/20 dense nojoint EEF + gripper).
# Usage:
#   MODEL_PATH=/path/to/versal9b DATASET_LIST_FILE=/path/to/my_datasets.yaml \
#     bash scripts/posttrain_versal9b.sh
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export EXP_NAME="${EXP_NAME:-versal9b_posttrain}"
exec bash "${SCRIPT_DIR}/posttrain_versal4b.sh" "$@"

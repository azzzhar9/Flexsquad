#!/bin/bash
set -euo pipefail

OUT_DIR="/app/data/derivatives/qsm/sub-1/anat"
mkdir -p "$OUT_DIR"
cd /app
python -m src.main "$@"

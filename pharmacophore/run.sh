#!/bin/bash
set -euo pipefail

mkdir -p /root/results
cd /root/app
python -m src.main "$@"

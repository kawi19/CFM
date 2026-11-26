#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export PROCESSES=16
export THREADS=64

echo "Downloading the full CC12M images (~1 TB) together with the DreamLIP captions into $DATA_DIR"
"$PYTHON" "$PROJECT/download_full_dreamlip.py" \
	--out "$DATA_DIR" \
	--processes "$PROCESSES" \
	--threads "$THREADS"

#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export CC12M_DIR=${1:-}
[[ -n "$CC12M_DIR" ]] || read -rp "Path to the CC12M webdataset shards (pixparse/cc12m-wds): " CC12M_DIR
CC12M_DIR=$(cd "$CC12M_DIR" && pwd)
export CAPTIONS_OUT=$PROJECT/data/dreamlip_captions

"$PYTHON" "$PROJECT/download_dreamlip_captions_only.py" \
	--cc12m_dir "$CC12M_DIR" \
	--out "$CAPTIONS_OUT"

#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export IMAGES="$PROJECT/COCO_test2014_000000272537.jpg"
export MAX_NEW_TOKENS=200
export OUT=$PROJECT/outputs/caption_$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
echo "$CKPT" > "$OUT/checkpoints.txt"

cd "$PROJECT"
"$PYTHON" caption.py \
	--ckpt "$CKPT" \
	--gemma_model "$GEMMA" \
	--attn_implementation "$ATTN" \
	--max_new_tokens "$MAX_NEW_TOKENS" \
	--images $IMAGES \
	2>&1 | tee "$OUT/caption.log"

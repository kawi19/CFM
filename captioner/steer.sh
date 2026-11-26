#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export DEMO_URL=https://nextcloud.mpi-klsb.mpg.de/index.php/s/n4t9qAe2ZiSoCPi/download
export CKPT=$PROJECT/checkpoints/cfm_captioner_demo.pt # Demo adapter + LoRA weights, applied on top of Gemma from Hugging Face
export ATTN=flash_attention_2 # Attention the demo checkpoint was trained with
export IMAGE=$PROJECT/COCO_test2014_000000272537.jpg
export REMOVE="1025 2994 5" # Concept indices you would like to zero-out.
export MAX_NEW_TOKENS=200
export OUT=$PROJECT/outputs/steer_sleeping-dog_remove${REMOVE// /-}_$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT" "$(dirname "$CKPT")"
if [[ ! -f "$CKPT" ]]; then
	wget -O "$CKPT.part" "$DEMO_URL"
	mv "$CKPT.part" "$CKPT"
fi
echo "$CKPT" > "$OUT/checkpoints.txt"

cd "$PROJECT"
"$PYTHON" steer.py \
	--ckpt "$CKPT" \
	--gemma_model "$GEMMA" \
	--attn_implementation "$ATTN" \
	--image "$IMAGE" \
	--max_new_tokens "$MAX_NEW_TOKENS" \
	--remove $REMOVE \
	2>&1 | tee "$OUT/steer.log"

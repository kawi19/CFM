#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export BATCH_SIZE=16
export ACCUM_STEPS=6
export LR1=0.01
export LR2=0.00001
export STAGE1_STEPS=78000
export STAGE2_STEPS=102000
export EXP_NAME=cfm_captioner_${LR1}-${LR2}
export OUT=$PROJECT/outputs/${EXP_NAME}_$(date +%Y%m%d-%H%M%S)
export WANDB_DIR=$OUT
mkdir -p "$OUT"
captions=()
[[ "$CAPTIONS_DB" == none ]] || captions=(--captions_db "$CAPTIONS_DB")

cd "$PROJECT"
"$PYTHON" train_captioner.py \
	--exp_name "$EXP_NAME" \
	--gemma_model "$GEMMA" \
	--attn_implementation "$ATTN" \
	--data_dir "$DATA_DIR" \
	"${captions[@]}" \
	--batch_size "$BATCH_SIZE" \
	--accum_steps "$ACCUM_STEPS" \
	--stage1_lr "$LR1" \
	--stage2_lr "$LR2" \
	--stage1_steps "$STAGE1_STEPS" \
	--stage2_steps "$STAGE2_STEPS" \
	--out "$OUT" \
	2>&1 | tee "$OUT/train.log"

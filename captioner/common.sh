export PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHON=${PYTHON:-python}
export PYTHONUNBUFFERED=1
export GEMMA=google/gemma-2-2b-it
export ATTN=${ATTN:-sdpa}
export CKPT=${CKPT:-/path/to/captioner_ckpt.pt} # LLM Lora + Adapter checkpoint
export DATA_DIR=${DATA_DIR:-$PROJECT/data/cc12m_dreamlip}
export CAPTIONS_DB=${CAPTIONS_DB:-none}

# CFM Gemma captioner

This is the code for downstream LVLM usage of our CFM model. Here we take an LLM (Gemma-2-2B-it), and do LLaVA-style finetuning on image captions. In principle, our code generalizes to other LLMs and instruction-tuning data (e.g. VQA).

As for the pipeline here, the downstream LLM captions an image from CFM's SAE reconstruction of its features (14x14 tokens, 512-d, 8192 concepts). Zeroing concepts before the SAE decoder removes them from the caption.

As for which concepts to steer on, you can inspect the concepts that activate for an image, and based on the labels decide which ones are related for the target category to be removed.

## Setup
1. Set up the CFM environment and checkpoints (including the SAE checkpoint and concept names) as in the CFM README, then install the extra packages:
   ```bash
   pip install peft img2dataset
   pip install flash-attn  # optional, for ATTN=flash_attention_2
   ```
2. Gemma-2-2B-it is gated on Hugging Face: accept its license there and log in with `huggingface-cli login`. Gemma's weights always come from Hugging Face; captioner checkpoints hold only the adapter and LoRA weights (~40 MB) that are applied on top of them.
3. Update `common.sh` if needed. It holds the settings shared by all scripts:
   - `PYTHON`: the Python of your CFM environment (default `python`).
   - `GEMMA`: the Hugging Face LLM (default `google/gemma-2-2b-it`); a checkpoint only works with the LLM it was trained on.
   - `ATTN`: Gemma's attention implementation, `sdpa` (default), `eager` or `flash_attention_2` (faster training, needs flash-attn). Caption and steer with the same one the checkpoint was trained with.
   - `CKPT`: path to a trained captioner checkpoint, used by `caption.sh` and `steer.sh`.
   - `DATA_DIR` and `CAPTIONS_DB`: the training data (see Training).

Run all commands from this folder. Logs and checkpoints go to `outputs/<name>_<date-time>/`.

## Training
The captioner trains on CC12M with the DreamLIP long captions (from Hugging Face). You can pick one of the following:

**If you already have CFM's CC12M shards**, download only the captions, then train on your shards with the caption index:
```bash
bash download_dreamlip_captions_only.sh /path/to/cc12m-wds
DATA_DIR=/path/to/cc12m-wds CAPTIONS_DB=data/dreamlip_captions/dreamlip_captions.sqlite bash train_captioner.sh
```

**Otherwise**, download the full CC12M images (~1 TB) together with the captions into `data/cc12m_dreamlip`, then train on them:
```bash
bash download_full_dreamlip.sh
bash train_captioner.sh
```

`DATA_DIR` and `CAPTIONS_DB` can also be set in `common.sh` instead of on the command line.

## Captioning and steering
Once the captioner is trained, provide the path to its checkpoint as `CKPT` (on the command line or in `common.sh`) for the captioning and steering scripts:
```bash
CKPT=outputs/<name>_<date-time>/ckpt_<step>.pt bash caption.sh   # caption the images in IMAGES
```

`steer.sh` is a demo: on its first run it downloads our [demo checkpoint](https://nextcloud.mpi-klsb.mpg.de/index.php/s/n4t9qAe2ZiSoCPi) (adapter and LoRA weights, 39 MB, trained with `flash_attention_2`) to `checkpoints/cfm_captioner_demo.pt`, then captions the sleeping dog (`COCO_test2014_000000272537.jpg`) before and after removing the concepts in `REMOVE`. To steer your own checkpoint, change `CKPT`, `ATTN`, `IMAGE` and `REMOVE` there.
```bash
bash steer.sh
```
It prints the concepts that activate on the image, then the caption before and after removing 1025 (dead asleep), 2994 (sleeping accommodation) and 5 (bed covering).

## Files
- `download_dreamlip_captions_only.py`: fetches the DreamLIP CC12M caption file and indexes it by image URL.
- `download_full_dreamlip.py`: fetches the caption file and downloads the images as webdataset shards with the captions included.
- `train_captioner.py`: trains the adapter first (`STAGE1_STEPS`), then the adapter and a Gemma LoRA (`STAGE2_STEPS`); steps count batches of `BATCH_SIZE` images with one optimizer update every `ACCUM_STEPS` batches, and every 3K updates the checkpoint (adapter and LoRA weights) is saved, replacing the previous one.
- `caption.py`: captions images with a trained checkpoint.
- `steer.py`: removes concepts (indices into `concept_names.txt`) and captions again; `steer.sh` runs it on the sleeping-dog demo.
- `captioner_utils.py`: the model, CFM loading and generation.

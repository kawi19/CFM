"""
Open-Vocabulary Segmentation (OVS) evaluation (paper Table 1 / App. B.7).

Evaluates CFM's concept-based segmentation against one or more of the dataset
configs in open_seg_configs/ (e.g. cfg_voc20, cfg_coco_stuff164k, ...), using
mmsegmentation's standard sliding-window test loop via cfm.CFM_segmentor.CFM_Segmentor.

--method thresholded reconstructs segmentation logits through the SAE concept
decoder (the "CFM" row in Table 1); --method clip_dinoiser is the opaque
CLIP-DINOiser baseline with no SAE, for a sanity check against the reported
baseline numbers.

--upsampler anyup upsamples the sparse concept activations before decoding ("+AnyUp"
in Table 1, App. B.7); --upsampler bilinear upsamples the reconstructed patch-wise
embeddings/logits instead.
"""

import csv
import datetime
import fcntl
import json
import os
from pathlib import Path

import numpy as np
from mmengine.config import Config
from mmengine.runner import Runner, set_random_seed

import cfm.custom_datasets  # noqa: F401  (registers the VOC20/COCOObject/PascalContext59/60 dataset classes)
from cfm.CFM_segmentor import CFM_Segmentor  # noqa: F401  (registers the CFM_Segmentor model)
from cfm import arg_parser
from cfm.utils import common_init

REPO_ROOT = Path(__file__).resolve().parents[3]
OPEN_SEG_CONFIG_DIR = REPO_ROOT / "open_seg_configs"

CSV_FIELDNAMES = [
    "timestamp", "dataset_config_name", "img_enc_name", "img_enc_name_for_saving",
    "sae_dataset", "sae_type", "k", "expansion_factor", "lr", "matryoshka_fractions",
    "use_threshold", "method", "upsampler", "config_name", "aAcc", "mIoU", "mAcc", "raw_results",
]


def normalize_metric_value(value):
    return value.item() if hasattr(value, "item") else value


def append_result_row(csv_path, row):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())
        fcntl.flock(f, fcntl.LOCK_UN)


def evaluate_one_config(dataset_config_name, args, work_dir):
    config_path = OPEN_SEG_CONFIG_DIR / f"{dataset_config_name}.py"
    if not config_path.exists():
        raise FileNotFoundError(f"Unknown open-seg config: {config_path}")

    cfg = Config.fromfile(str(config_path))
    if not os.path.isabs(cfg.model.name_path):
        cfg.model.name_path = os.path.abspath(
            os.path.join(os.path.dirname(config_path), cfg.model.name_path)
        )
    cfg.work_dir = str(work_dir)
    cfg.model.method = args.method
    cfg.model.upsampler = args.upsampler
    cfg.model.args = args

    runner = Runner.from_cfg(cfg)
    results = runner.test()
    return {metric: normalize_metric_value(value) for metric, value in results.items()}


def main():
    parser = arg_parser.get_default_parser()
    parser.add_argument(
        "--method", default="thresholded", choices=["thresholded", "clip_dinoiser"],
        help="'thresholded' is the CFM row in Table 1 (SAE concept reconstruction); "
             "'clip_dinoiser' is the opaque CLIP-DINOiser baseline (no SAE).",
    )
    parser.add_argument(
        "--upsampler", default="anyup", choices=["bilinear", "anyup", "anyup_logits"],
        help="'anyup' is the '+AnyUp' row in Table 1; 'bilinear' is the plain patch-wise row.",
    )
    parser.add_argument(
        "--dataset_config_name", type=str, action="append", required=True,
        help="An open_seg_configs name to evaluate, e.g. cfg_voc20. Repeat the flag for several datasets.",
    )
    parser.add_argument("--work_dir", type=str, default=None, help="Defaults to <repo_root>/output.")
    parser.add_argument(
        "--results_csv", type=str, default=None,
        help="If set, also appends one row per dataset to this CSV file (for sweeping multiple runs).",
    )
    args = parser.parse_args()
    common_init(args)
    set_random_seed(42)

    work_dir = Path(args.work_dir) if args.work_dir else REPO_ROOT / "output"

    miou_results = {}
    for dataset_config_name in args.dataset_config_name:
        print(f"Evaluating config: {dataset_config_name} (method={args.method}, upsampler={args.upsampler})")
        results = evaluate_one_config(dataset_config_name, args, work_dir)
        miou_results[dataset_config_name] = results.get("mIoU")
        print(f"Results for {dataset_config_name}: {results}")

        if args.results_csv:
            row = {
                "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                "dataset_config_name": dataset_config_name,
                "img_enc_name": args.img_enc_name,
                "img_enc_name_for_saving": args.img_enc_name_for_saving,
                "sae_dataset": args.sae_dataset,
                "sae_type": args.sae_type,
                "k": args.k,
                "expansion_factor": args.expansion_factor,
                "lr": args.lr,
                "matryoshka_fractions": args.matryoshka_fractions,
                "use_threshold": args.use_threshold,
                "method": args.method,
                "upsampler": args.upsampler,
                "config_name": args.config_name,
                "aAcc": results.get("aAcc", ""),
                "mIoU": results.get("mIoU", ""),
                "mAcc": results.get("mAcc", ""),
                "raw_results": json.dumps(results, sort_keys=True),
            }
            append_result_row(Path(args.results_csv), row)

    print("\nSummary of mIoU results:")
    for dataset_config_name, miou in miou_results.items():
        print(f"  {dataset_config_name}: mIoU = {miou}")
    finite = [m for m in miou_results.values() if m is not None]
    if finite:
        print(f"Average mIoU across {len(finite)} configs: {np.mean(finite):.4f}")


if __name__ == "__main__":
    main()

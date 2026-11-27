"""Run FaCT's C2Score-minimal implementation on a dumped concept directory."""

import argparse
import importlib
import json
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm as plain_tqdm


REPO_ROOT = Path(__file__).resolve().parents[3]
C2_MINIMAL_DIR = REPO_ROOT / "third_party" / "FaCT" / "C2Score-minimal"


def install_tqdm_rich_fallback():
    """FaCT's minimal script imports tqdm.rich, which needs rich installed."""
    try:
        importlib.import_module("tqdm.rich")
    except ModuleNotFoundError as error:
        if error.name != "rich":
            raise
        fallback = types.ModuleType("tqdm.rich")
        fallback.tqdm = plain_tqdm
        sys.modules["tqdm.rich"] = fallback


def safe_filename_stem(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def load_activation_counts(concept_dump_path):
    metadata_pt = concept_dump_path / "c2_top_activation_metadata.pt"
    metadata_json = concept_dump_path / "c2_top_activation_metadata.json"

    metadata = None
    if metadata_pt.exists():
        metadata = torch.load(metadata_pt, map_location="cpu")
    elif metadata_json.exists():
        with metadata_json.open("r") as f:
            metadata = json.load(f)

    if not metadata:
        return None, None

    activation_counts = metadata.get("activation_counts")
    if not activation_counts:
        return None, metadata

    return {str(concept_id): int(count) for concept_id, count in activation_counts.items()}, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--concept_dump_path", type=Path, required=True)
    parser.add_argument("--method_name", type=str, required=True)
    parser.add_argument("--min_entry_count", type=int, default=0)
    parser.add_argument("--output_path", type=Path, default=None)
    args = parser.parse_args()

    sys.path.insert(0, str(C2_MINIMAL_DIR))
    install_tqdm_rich_fallback()
    from c2_score_minimal import c2_score_minimal

    safe_method_name = safe_filename_stem(args.method_name)
    if safe_method_name != args.method_name:
        print(f"Sanitized method_name for checkpoint filename: {args.method_name} -> {safe_method_name}")

    previous_cwd = Path.cwd()
    output_parent = args.output_path.parent if args.output_path is not None else previous_cwd
    output_parent.mkdir(parents=True, exist_ok=True)

    try:
        os.chdir(output_parent)
        activation_counts, metadata = load_activation_counts(args.concept_dump_path)
        if activation_counts is None:
            print("No activation-count metadata found; min_entry_count will use saved entry count.")
        else:
            threshold = metadata.get("activation_count_threshold", "unknown") if metadata else "unknown"
            print(
                "Using activation-count metadata for min_entry_count "
                f"(threshold={threshold}); saved top-k entry count no longer controls filtering."
            )
        scores = c2_score_minimal(
            method_name=safe_method_name,
            concept_dump_path=args.concept_dump_path,
            min_entry_count=args.min_entry_count,
            activation_counts=activation_counts,
        )
    finally:
        os.chdir(previous_cwd)

    finite_scores = [float(value) for value in scores.values() if np.isfinite(float(value))]
    score_value = float(np.mean(finite_scores)) if finite_scores else float("nan")

    if args.output_path is not None:
        torch.save(
            {
                "scores": scores,
                "mean_c2_score": score_value,
                "concept_dump_path": str(args.concept_dump_path),
                "method_name": args.method_name,
                "safe_method_name": safe_method_name,
                "min_entry_count": args.min_entry_count,
                "min_entry_count_source": "activation_counts" if activation_counts is not None else "saved_entries",
                "num_finite_scores": len(finite_scores),
                "num_nan_scores": len(scores) - len(finite_scores),
                "implementation": "FaCT/C2Score-minimal/c2_score_minimal.py",
            },
            args.output_path,
        )

    print(f"C2-Score over {len(scores)} concepts: {score_value:.4f}")


if __name__ == "__main__":
    main()

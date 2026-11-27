import argparse
import csv
import json
import os
import os.path as osp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cfm import config


DEFAULT_MF = "[0.008,0.03,0.06,0.12,0.24,0.542]"


def split_run_spec(run_str):
    parts = []
    start = 0
    bracket_depth = 0
    for idx, char in enumerate(run_str):
        if char in "[({":
            bracket_depth += 1
        elif char in "])}":
            bracket_depth = max(0, bracket_depth - 1)
        elif char == "," and bracket_depth == 0:
            parts.append(run_str[start:idx])
            start = idx + 1
    parts.append(run_str[start:])
    return parts


def parse_run(run_str):
    out = {}
    for part in split_run_spec(run_str):
        if "=" not in part:
            raise ValueError(f"Run entries must be key=value, got {part!r} in {run_str!r}")
        key, value = part.split("=", 1)
        out[key.strip()] = value.strip()
    required = ["label", "sae_dataset", "sae_type", "img_enc_name", "k", "expansion_factor", "lr"]
    missing = [key for key in required if key not in out]
    if missing:
        raise ValueError(f"Missing run keys {missing} in {run_str!r}")
    out["k"] = int(out["k"])
    out["expansion_factor"] = int(out["expansion_factor"])
    out["lr"] = float(out["lr"])
    out.setdefault("matryoshka_fractions", DEFAULT_MF)
    out.setdefault("l1_penalty", "1e-05")
    return out


def config_name_for_run(run):
    sae_type = run["sae_type"]
    if sae_type == "matryoshka":
        return f"k_{run['k']}_ef_{run['expansion_factor']}_lr_{run['lr']}_mf_{run['matryoshka_fractions']}"
    if sae_type in {"topk", "batch_topk"}:
        return f"k_{run['k']}_ef_{run['expansion_factor']}_lr_{run['lr']}"
    if sae_type == "standard":
        return f"l1_{run['l1_penalty']}_ef_{run['expansion_factor']}_lr_{run['lr']}"
    raise ValueError(f"Unsupported sae_type: {sae_type}")


def metrics_dir_for_run(run, analysis_dir, metrics_subdir):
    img_enc_name_for_saving = run["img_enc_name"].replace("/", "")
    return osp.join(
        analysis_dir,
        "task_agnosticity",
        run["sae_dataset"],
        img_enc_name_for_saving,
        config_name_for_run(run),
        metrics_subdir,
    )


def load_tensor(path):
    if not osp.exists(path):
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu")


def load_metrics(run, analysis_dir, metrics_subdir, percentile, background_suffix):
    metrics_dir = metrics_dir_for_run(run, analysis_dir, metrics_subdir)
    suffix = f"{percentile}{background_suffix}"
    return {
        "metrics_dir": metrics_dir,
        "part_iou": load_tensor(osp.join(metrics_dir, f"part_IoU{suffix}.pt")).float(),
        "local_coverage": load_tensor(osp.join(metrics_dir, f"local_coverage{suffix}.pt")).float(),
        "pureness": load_tensor(osp.join(metrics_dir, f"pureness{suffix}.pt")).float(),
        "consistency_confidence": load_tensor(osp.join(metrics_dir, f"consistency_confidence{suffix}.pt")).float(),
        "consistency_entropy": load_tensor(osp.join(metrics_dir, f"consistency_entropy{suffix}.pt")).float(),
        "part_confidence": load_tensor(osp.join(metrics_dir, f"part_confidence{suffix}.pt")).float(),
        "num_img_activations": load_tensor(osp.join(metrics_dir, "num_img_activations.pt")).float(),
        "sum_img_activations": load_tensor(osp.join(metrics_dir, "sum_img_activations.pt")).float(),
        "consistent_iou": load_tensor(osp.join(metrics_dir, f"consistent_iou{suffix}.pt")).float(),
        "consistent_local_coverage": load_tensor(osp.join(metrics_dir, f"consistent_local_coverage{suffix}.pt")).float(),
    }


def finite_mean(tensor):
    tensor = tensor.float()
    mask = torch.isfinite(tensor)
    if mask.sum() == 0:
        return float("nan")
    return float(tensor[mask].mean().item())


def masked_mean(tensor, mask):
    tensor = tensor.float()
    mask = mask.bool() & torch.isfinite(tensor)
    if mask.sum() == 0:
        return float("nan")
    return float(tensor[mask].mean().item())


def foreground_labels(tensor, background_label):
    if background_label < 0:
        return tensor
    if tensor.ndim == 1 and tensor.numel() > background_label:
        keep = torch.ones(tensor.numel(), dtype=torch.bool)
        keep[background_label] = False
        return tensor[keep]
    return tensor


def summarize_run(run, metrics, min_images, background_label):
    concept_mask = metrics["num_img_activations"] >= min_images
    consistent_iou_by_label = metrics["consistent_iou"].max(dim=0).values
    consistent_lc_by_label = metrics["consistent_local_coverage"].max(dim=0).values
    part_iou_fg = foreground_labels(metrics["part_iou"], background_label)
    local_coverage_fg = foreground_labels(metrics["local_coverage"], background_label)
    consistent_iou_fg = foreground_labels(consistent_iou_by_label, background_label)
    consistent_lc_fg = foreground_labels(consistent_lc_by_label, background_label)
    return {
        "label": run["label"],
        "sae_dataset": run["sae_dataset"],
        "sae_type": run["sae_type"],
        "img_enc_name": run["img_enc_name"],
        "k": run["k"],
        "expansion_factor": run["expansion_factor"],
        "lr": run["lr"],
        "config_name": config_name_for_run(run),
        "metrics_dir": metrics["metrics_dir"],
        "concepts_total": int(metrics["num_img_activations"].numel()),
        "concepts_min_images": int(concept_mask.sum().item()),
        "part_iou_mean_fg": finite_mean(part_iou_fg),
        "local_coverage_mean_fg": finite_mean(local_coverage_fg),
        "consistent_iou_mean_fg": finite_mean(consistent_iou_fg),
        "consistent_local_coverage_mean_fg": finite_mean(consistent_lc_fg),
        "impurity_mean_masked": masked_mean(metrics["pureness"], concept_mask),
        "consistency_confidence_mean_masked": masked_mean(metrics["consistency_confidence"], concept_mask),
        "consistency_entropy_mean_masked": masked_mean(metrics["consistency_entropy"], concept_mask),
        "activation_count_mean": finite_mean(metrics["num_img_activations"]),
    }


def clean_np(tensor):
    values = tensor.detach().cpu().float()
    values = values[torch.isfinite(values)]
    return values.numpy()


def do_violinplot_with_connections(tensors, y_label, labels, title, output_path):
    data = [clean_np(t) for t in tensors]
    min_len = min(len(arr) for arr in data)
    aligned = np.stack([arr[:min_len] for arr in data], axis=1) if min_len > 0 else None

    plt.figure(figsize=(10, 6))
    parts = plt.violinplot(data, showmeans=True, showmedians=False, showextrema=False)
    for pc in parts["bodies"]:
        pc.set_facecolor("#87CEFA")
        pc.set_edgecolor("grey")
        pc.set_alpha(0.6)

    x_positions = np.arange(1, len(data) + 1)
    if aligned is not None:
        for row in aligned:
            plt.plot(x_positions, row, marker="o", markersize=3, alpha=0.6, color="black", linewidth=0.5)

    for i, arr in enumerate(data, start=1):
        if len(arr) == 0:
            continue
        mean_val = np.mean(arr)
        plt.text(i, mean_val + 0.02, f"{mean_val:.3f}", ha="center", va="bottom", fontsize=14, color="red")
    plt.xticks(x_positions, labels, rotation=0)
    plt.ylabel(y_label)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def hexbin_plot(ax, y, ylabel, title, mask=None, ylim=1.5, gridsize=30, cmap="Blues", alpha=0.7, y_ticks=False):
    x = torch.arange(len(y))
    if mask is None:
        mask = torch.isfinite(y)
    mask = mask.bool() & torch.isfinite(y)
    x_clean = x[mask].numpy()
    y_clean = y[mask].float().numpy()
    hb = ax.hexbin(x_clean, y_clean, gridsize=gridsize, cmap=cmap, mincnt=1, alpha=alpha)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Concept Index")
    ax.set_ylim(0, ylim)
    if not y_ticks:
        ax.tick_params("y", labelleft=False)
    title = f"{title} mean: {np.round(float(np.mean(y_clean)) if len(y_clean) else np.nan, 4)}"
    ax.set_title(title, fontsize=16)
    plt.colorbar(hb, ax=ax, label="Counts")


def write_summary(summary_rows, output_dir, summary_prefix):
    csv_path = osp.join(output_dir, f"{summary_prefix}_summary.csv")
    json_path = osp.join(output_dir, f"{summary_prefix}_summary.json")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    with open(json_path, "w") as f:
        json.dump(summary_rows, f, indent=2)
    print(f"\nSaved raw summary CSV: {csv_path}")
    print(f"Saved raw summary JSON: {json_path}")
    print("\nRaw final numbers:")
    for row in summary_rows:
        print(
            f"{row['label']}: "
            f"part_iou={row['part_iou_mean_fg']:.4f}, "
            f"local_cov={row['local_coverage_mean_fg']:.4f}, "
            f"consistent_iou={row['consistent_iou_mean_fg']:.4f}, "
            f"consistent_local_cov={row['consistent_local_coverage_mean_fg']:.4f}, "
            f"impurity={row['impurity_mean_masked']:.4f}, "
            f"concepts>=min={row['concepts_min_images']}/{row['concepts_total']}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, help="Comma-separated key=value run spec. Required keys: label,sae_dataset,sae_type,img_enc_name,k,expansion_factor,lr")
    parser.add_argument("--analysis_dir", type=str, default=config.analysis_dir)
    parser.add_argument("--output_dir", type=str, default="output/concept_metrics_plots")
    parser.add_argument("--metrics_subdir", type=str, required=True,
                         help="Matches eval_concept_metrics.py's metrics_subdir, e.g. part_imagenet or coco_stuff.")
    parser.add_argument("--dataset_title", type=str, required=True, help="e.g. PartImageNet or COCO-Stuff.")
    parser.add_argument("--plot_prefix", type=str, required=True, help="Filename prefix for the saved plots.")
    parser.add_argument("--summary_prefix", type=str, required=True, help="Filename prefix for the summary CSV/JSON.")
    parser.add_argument("--percentile", type=int, default=90)
    parser.add_argument("--background_suffix", type=str, default="no_background")
    parser.add_argument("--background_label", type=int, required=True,
                         help="40 for PartImageNet, 0 for COCO-Stuff (matches eval_concept_metrics.py).")
    parser.add_argument("--min_images", type=int, required=True,
                         help="5 for PartImageNet, 20 for COCO-Stuff, per the paper's App. A.1 impurity threshold.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    runs = [parse_run(run) for run in args.run]
    loaded = [(run, load_metrics(run, args.analysis_dir, args.metrics_subdir, args.percentile, args.background_suffix)) for run in runs]
    labels = [run["label"] for run, _ in loaded]
    summary_rows = [summarize_run(run, metrics, args.min_images, args.background_label) for run, metrics in loaded]
    write_summary(summary_rows, args.output_dir, args.summary_prefix)

    do_violinplot_with_connections(
        [foreground_labels(metrics["part_iou"], args.background_label) for _, metrics in loaded],
        y_label="Locality IoU",
        title=args.dataset_title,
        labels=labels,
        output_path=osp.join(args.output_dir, f"{args.plot_prefix}_locality_iou.pdf"),
    )
    do_violinplot_with_connections(
        [foreground_labels(metrics["local_coverage"], args.background_label) for _, metrics in loaded],
        y_label="Local Coverage",
        title=args.dataset_title,
        labels=labels,
        output_path=osp.join(args.output_dir, f"{args.plot_prefix}_local_coverage.pdf"),
    )
    do_violinplot_with_connections(
        [foreground_labels(metrics["consistent_iou"].max(dim=0).values, args.background_label) for _, metrics in loaded],
        y_label="Consistency IoU",
        title=args.dataset_title,
        labels=labels,
        output_path=osp.join(args.output_dir, f"{args.plot_prefix}_consistency_iou.pdf"),
    )
    do_violinplot_with_connections(
        [foreground_labels(metrics["consistent_local_coverage"].max(dim=0).values, args.background_label) for _, metrics in loaded],
        y_label="Consistency Local Coverage",
        title=args.dataset_title,
        labels=labels,
        output_path=osp.join(args.output_dir, f"{args.plot_prefix}_consistency_local_coverage.pdf"),
    )

    fig, axes = plt.subplots(1, len(loaded), figsize=(max(4 * len(loaded), 6), 4), squeeze=False)
    for idx, (run, metrics) in enumerate(loaded):
        mask = metrics["num_img_activations"] >= args.min_images
        hexbin_plot(
            axes[0, idx],
            metrics["pureness"],
            "Impurity" if idx == 0 else "",
            run["label"],
            mask=mask,
            ylim=1.5,
            y_ticks=idx == 0,
        )
    plt.tight_layout()
    plt.savefig(osp.join(args.output_dir, f"{args.plot_prefix}_impurity_hexbin.pdf"))
    plt.close()


if __name__ == "__main__":
    main()

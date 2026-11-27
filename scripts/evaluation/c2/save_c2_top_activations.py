"""
Dump top activating images and local activation maps in the C2Score-minimal
dummy_dir format.

Output layout:
  output_dir/
    concept_0000/
      id_123_act_4.5678.jpg
      id_123_actmap.pt

The filenames intentionally match C2Score-minimal's default
load_top_activations() pattern.
"""

import json
import os.path as osp
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from cfm import arg_parser, config
from cfm.cfm import CFM
from cfm.utils import common_init, get_img_model, get_probe_dataset
from dictionary_learning.utils import load_dictionary


def tensor_to_pil(img_tensor):
    img_tensor = img_tensor.detach().cpu().float().clamp(0, 1)
    img_np = img_tensor.permute(1, 2, 0).numpy()
    img_np = (img_np * 255).round().astype(np.uint8)
    return Image.fromarray(img_np)


def infer_num_concepts(autoencoder):
    if hasattr(autoencoder, "dict_size"):
        return int(autoencoder.dict_size)
    if hasattr(autoencoder, "W_dec"):
        return int(autoencoder.W_dec.shape[0])
    if hasattr(autoencoder, "decoder") and hasattr(autoencoder.decoder, "weight"):
        return int(autoencoder.decoder.weight.shape[1])
    raise AttributeError("Could not infer number of SAE concepts.")


def update_global_topk(global_values, global_indices, batch_values, batch_indices, top_k):
    values_cat = torch.cat([global_values, batch_values], dim=1)
    indices_cat = torch.cat([global_indices, batch_indices], dim=1)
    top_values, top_pos = torch.topk(values_cat, k=top_k, dim=1, largest=True, sorted=True)
    top_indices = torch.gather(indices_cat, 1, top_pos)
    return top_values, top_indices


def find_top_images(
    args,
    cfm,
    dataloader,
    total_images,
    num_concepts,
    top_k,
    min_activation,
    concept_start,
    concept_end,
    return_activation_counts=False,
):
    concept_slice = slice(concept_start, concept_end)
    num_selected_concepts = concept_end - concept_start
    global_values = torch.full((num_selected_concepts, top_k), -float("inf"))
    global_indices = torch.full((num_selected_concepts, top_k), -1, dtype=torch.long)
    activation_counts = torch.zeros(num_selected_concepts, dtype=torch.long)

    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(tqdm(dataloader, desc="Finding top activations")):
            images = images.to(args.device, non_blocking=True)
            activations = cfm.get_aggregated_concept_activations(
                images,
                construction_method=args.probe_aggregation_method,
                use_threshold=True,
            )
            activations = activations[:, concept_slice].detach().cpu()
            activation_counts += (activations > min_activation).sum(dim=0).long()

            batch_top_k = min(top_k, activations.shape[0])
            batch_values, batch_pos = torch.topk(
                activations,
                k=batch_top_k,
                dim=0,
                largest=True,
                sorted=True,
            )
            batch_values = batch_values.transpose(0, 1).contiguous()
            batch_indices = batch_pos.transpose(0, 1).contiguous() + batch_idx * dataloader.batch_size

            if batch_top_k < top_k:
                pad = top_k - batch_top_k
                batch_values = torch.cat(
                    [batch_values, torch.full((num_selected_concepts, pad), -float("inf"))],
                    dim=1,
                )
                batch_indices = torch.cat(
                    [batch_indices, torch.full((num_selected_concepts, pad), -1, dtype=torch.long)],
                    dim=1,
                )

            global_values, global_indices = update_global_topk(
                global_values,
                global_indices,
                batch_values,
                batch_indices,
                top_k,
            )

            del images, activations, batch_values, batch_indices
            if batch_idx % 20 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

    top_by_concept = {}
    for local_concept_idx in range(num_selected_concepts):
        concept_idx = concept_start + local_concept_idx
        entries = []
        for value, image_idx in zip(global_values[local_concept_idx], global_indices[local_concept_idx]):
            value = float(value.item())
            image_idx = int(image_idx.item())
            if image_idx >= 0 and np.isfinite(value) and value > min_activation and image_idx < total_images:
                entries.append((value, image_idx))
        top_by_concept[concept_idx] = entries
    if return_activation_counts:
        counts_by_concept = {
            concept_start + local_idx: int(count.item())
            for local_idx, count in enumerate(activation_counts)
        }
        return top_by_concept, counts_by_concept
    return top_by_concept


def save_c2_dump(args, cfm, dataset, top_by_concept, output_dir, actmap_batch_size, activation_counts=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "top_activations": {},
        "top_k": args.top_k,
        "min_activation": args.min_activation,
        "probe_dataset": args.probe_dataset,
        "probe_split": args.probe_split,
        "img_enc_name": args.img_enc_name,
        "config_name": args.config_name,
        "probe_aggregation_method": args.probe_aggregation_method,
        "activation_count_threshold": args.min_activation,
        "activation_counts": {
            f"concept_{concept_idx:04d}": int(count)
            for concept_idx, count in (activation_counts or {}).items()
        },
    }

    with torch.no_grad():
        for concept_idx, entries in tqdm(top_by_concept.items(), desc="Saving C2 concept dirs"):
            if not entries:
                continue

            concept_dir = output_dir / f"concept_{concept_idx:04d}"
            concept_dir.mkdir(parents=True, exist_ok=True)

            image_tensors = [dataset[image_idx][0] for _, image_idx in entries]
            concept_maps = []
            for start in range(0, len(image_tensors), actmap_batch_size):
                batch = torch.stack(image_tensors[start:start + actmap_batch_size]).to(args.device)
                maps = cfm.get_concept_activation_map(batch, use_threshold=True)
                concept_maps.extend(maps[:, concept_idx].detach().cpu())
                del batch, maps
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            stats["top_activations"][concept_idx] = []
            for (activation_value, image_idx), img_tensor, act_map in zip(entries, image_tensors, concept_maps):
                image_id = str(image_idx)
                image_path = concept_dir / f"id_{image_id}_act_{activation_value:.4f}.jpg"
                actmap_path = concept_dir / f"id_{image_id}_actmap.pt"

                tensor_to_pil(img_tensor).save(image_path, quality=95)
                torch.save(act_map.float(), actmap_path)
                stats["top_activations"][concept_idx].append(
                    {"image_idx": image_idx, "activation": activation_value}
                )

    torch.save(stats, output_dir / "c2_top_activation_metadata.pt")
    with (output_dir / "c2_top_activation_metadata.json").open("w") as f:
        json.dump(stats, f, indent=2)


def main():
    parser = arg_parser.get_default_parser()
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--actmap_batch_size", type=int, default=8)
    parser.add_argument("--min_activation", type=float, default=0.0)
    parser.add_argument("--concept_start", type=int, default=0)
    parser.add_argument("--concept_end", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()
    common_init(args, disable_make_dirs=True)

    if args.probe_dataset == "cc12m":
        raise NotImplementedError(
            "This C2 dumper expects an indexable dataset so it can reload top images "
            "by image index. Use ImageNet/Places-style probe datasets."
        )
    if args.probe_aggregation_method != "max":
        raise NotImplementedError("CFM.get_aggregated_concept_activations currently supports max only.")

    print("Loading model and SAE...")
    model, preprocess = get_img_model(args)
    base_path = osp.join(args.save_dir_sae_ckpts["img"], args.save_suffix) + args.config_name + "/trainer_0"
    autoencoder, _ = load_dictionary(base_path, args.device)
    cfm = CFM(feature_extractor=model, autoencoder=autoencoder, device=args.device)
    cfm.eval()

    num_concepts = infer_num_concepts(autoencoder)
    concept_end = args.concept_end if args.concept_end is not None else num_concepts
    concept_end = min(concept_end, num_concepts)
    if args.concept_start < 0 or concept_end <= args.concept_start:
        raise ValueError(f"Invalid concept range: {args.concept_start}:{concept_end}")

    if args.output_dir is None:
        output_dir = osp.join(
            config.analysis_dir,
            "c2_score",
            args.sae_dataset,
            args.img_enc_name_for_saving,
            args.config_name,
            f"{args.probe_dataset}_{args.probe_split}_top_{args.top_k}",
        )
    else:
        output_dir = args.output_dir

    print("Loading probe dataset...")
    dataset = get_probe_dataset(
        args.probe_dataset,
        args.probe_split,
        args.probe_dataset_root_dir,
        preprocess_fn=preprocess,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    print("Configuration:")
    print(f"  output_dir: {output_dir}")
    print(f"  dataset size: {len(dataset)}")
    print(f"  concept range: {args.concept_start}:{concept_end} / {num_concepts}")
    print(f"  top_k: {args.top_k}")
    print(f"  min_activation: {args.min_activation}")

    top_by_concept, activation_counts = find_top_images(
        args=args,
        cfm=cfm,
        dataloader=dataloader,
        total_images=len(dataset),
        num_concepts=num_concepts,
        top_k=args.top_k,
        min_activation=args.min_activation,
        concept_start=args.concept_start,
        concept_end=concept_end,
        return_activation_counts=True,
    )
    save_c2_dump(
        args=args,
        cfm=cfm,
        dataset=dataset,
        top_by_concept=top_by_concept,
        output_dir=output_dir,
        actmap_batch_size=args.actmap_batch_size,
        activation_counts=activation_counts,
    )
    print(f"Done. C2-compatible dump saved to: {output_dir}")


if __name__ == "__main__":
    main()

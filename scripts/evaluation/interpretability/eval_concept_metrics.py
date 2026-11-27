"""
Computes CFM's Locality / Consistency / Impurity metrics (paper App. A.1) for a
single dataset, selected via --dataset {partimagenet, coco_stuff}.

Concept support is determined per concept via an independent 90% cumulative-energy
threshold (energy_threshold_batched), ground-truth masks are dilated with a 3x3
max-pool before IoU/impurity, and the Consistency aggregation (compute_fast_metrics_for_image)
counts an image whenever either the concept or the label is present (union), not only
when both are present.

Run scripts/evaluation/interpretability/summarize_concept_metrics.py afterwards to turn
the saved .pt tensors into the paper's summary numbers and plots.
"""

import os
import os.path as osp

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm.auto import tqdm

from cfm import arg_parser, config
from cfm.utils import common_init, get_img_model
from dictionary_learning.utils import load_dictionary


def get_clip_like_transforms_v2(target_shortest=224, crop_size=224):
    image_transform = transforms.Compose([
        transforms.Resize(target_shortest, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
    ])
    mask_transform = transforms.Compose([
        transforms.Resize(target_shortest, interpolation=InterpolationMode.NEAREST),
        transforms.CenterCrop(crop_size),
        transforms.PILToTensor(),
    ])
    return image_transform, mask_transform


class PartImageNetDataset(Dataset):
    def __init__(self, root_dir, split="val", use_whole=False, transform=None, mask_transform=None):
        self.root_dir = root_dir
        self.split = split
        self.use_whole = use_whole
        self.transform = transform
        self.mask_transform = mask_transform
        self.img_dir = os.path.join(root_dir, "images", split)
        self.mask_dir = os.path.join(root_dir, "annotations", f"{split}_whole" if use_whole else split)
        self.samples = []
        self._collect_samples()

    def _collect_samples(self):
        if not os.path.exists(self.img_dir):
            raise FileNotFoundError(f"Image directory not found: {self.img_dir}")
        if not os.path.exists(self.mask_dir):
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")
        for root, _, files in os.walk(self.img_dir):
            for file in files:
                if not file.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                img_path = os.path.join(root, file)
                rel_path = os.path.relpath(img_path, self.img_dir)
                mask_path = os.path.join(self.mask_dir, os.path.splitext(rel_path)[0] + ".png")
                if not os.path.exists(mask_path):
                    continue
                filename_base = os.path.splitext(file)[0]
                category = filename_base.split("_")[0] if filename_base.startswith("n") and "_" in filename_base else "unknown"
                self.samples.append({"image_path": img_path, "mask_path": mask_path, "category": category, "filename": file})
        print(f"Found {len(self.samples)} samples for {self.split} split")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["image_path"]).convert("RGB")
        mask = np.array(Image.open(sample["mask_path"]))
        if len(mask.shape) == 3:
            mask = mask[:, :, 0]
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)
        mask = Image.fromarray(mask.astype(np.uint8))
        if self.mask_transform:
            mask = self.mask_transform(mask).long()
        else:
            mask = torch.from_numpy(np.array(mask)).long()
        return {"image": image, "mask": mask, "category": sample["category"], "filename": sample["filename"]}


class COCOStuffDataset(Dataset):
    def __init__(
        self,
        root_dir,
        split="val2017",
        img_subdir=None,
        ann_subdir=None,
        seg_map_suffix="_labelTrainIds.png",
        ignore_label=255,
        label_offset=0,
        label_wrap_offset=0,
        transform=None,
        mask_transform=None,
    ):
        self.root_dir = root_dir
        self.split = split
        self.img_dir = osp.join(root_dir, img_subdir or osp.join("images", split))
        self.ann_dir = osp.join(root_dir, ann_subdir or osp.join("annotations", split))
        self.seg_map_suffix = seg_map_suffix
        self.ignore_label = ignore_label
        self.label_offset = label_offset
        self.label_wrap_offset = label_wrap_offset
        self.transform = transform
        self.mask_transform = mask_transform
        self.samples = []
        self._collect_samples()

    def _collect_samples(self):
        if not osp.exists(self.img_dir):
            raise FileNotFoundError(f"Image directory not found: {self.img_dir}")
        if not osp.exists(self.ann_dir):
            raise FileNotFoundError(f"Annotation directory not found: {self.ann_dir}")
        for file in sorted(os.listdir(self.img_dir)):
            if not file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            stem = osp.splitext(file)[0]
            mask_path = osp.join(self.ann_dir, stem + self.seg_map_suffix)
            if not osp.exists(mask_path):
                continue
            self.samples.append({
                "image_path": osp.join(self.img_dir, file),
                "mask_path": mask_path,
                "filename": file,
            })
        if len(self.samples) == 0:
            raise RuntimeError(
                f"No image/mask pairs found in {self.img_dir} and {self.ann_dir} "
                f"with suffix {self.seg_map_suffix!r}."
            )
        print(f"Found {len(self.samples)} COCO-Stuff samples for {self.split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["image_path"]).convert("RGB")
        mask = np.array(Image.open(sample["mask_path"]))
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        if self.label_wrap_offset != 0:
            mask = (mask.astype(np.uint8) + np.uint8(self.label_wrap_offset)).astype(np.uint8)
        elif self.label_offset != 0:
            valid = mask != self.ignore_label
            mask = mask.astype(np.int64)
            mask[valid] += self.label_offset
        image = self.transform(image) if self.transform else transforms.ToTensor()(image)
        mask = Image.fromarray(mask.astype(np.uint8))
        mask = self.mask_transform(mask).long() if self.mask_transform else torch.from_numpy(np.array(mask)).long()
        return {"image": image, "mask": mask, "filename": sample["filename"]}


def infer_num_concepts(autoencoder):
    if hasattr(autoencoder, "dict_size"):
        return int(autoencoder.dict_size)
    if hasattr(autoencoder, "W_dec"):
        return int(autoencoder.W_dec.shape[0])
    if hasattr(autoencoder, "decoder") and hasattr(autoencoder.decoder, "weight"):
        return int(autoencoder.decoder.weight.shape[1])
    raise AttributeError("Could not infer number of concepts.")


def _class_name(value):
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return getattr(value, "__name__", str(value))


def is_standard_sae(args, ae_config=None):
    dict_class = None
    if ae_config is not None:
        dict_class = _class_name(ae_config.get("trainer", {}).get("dict_class"))
    return args.sae_type == "standard" or dict_class == "AutoEncoder"


def keep_topk_concepts_per_image(concept_maps, k):
    """Keep the k concepts with largest positive spatial mass per image."""
    if k is None or k <= 0:
        return concept_maps

    squeeze_batch = False
    if concept_maps.ndim == 3:
        concept_maps = concept_maps.unsqueeze(0)
        squeeze_batch = True
    if concept_maps.ndim != 4:
        raise ValueError(f"Expected concept maps with shape [B,C,H,W] or [C,H,W], got {tuple(concept_maps.shape)}")

    num_concepts = concept_maps.shape[1]
    k = min(k, num_concepts)
    scores = concept_maps.clamp_min(0).flatten(start_dim=2).sum(dim=2)
    topk_idx = torch.topk(scores, k=k, dim=1).indices
    keep = torch.zeros_like(scores, dtype=torch.bool)
    keep.scatter_(1, topk_idx, True)
    concept_maps = concept_maps * keep[:, :, None, None].to(concept_maps.dtype)

    if squeeze_batch:
        concept_maps = concept_maps.squeeze(0)
    return concept_maps


def get_dense_feature_maps(model, images):
    if hasattr(model, "get_pooled_feats"):
        return model.get_pooled_feats(images)
    if hasattr(model, "get_projected_patch_feats"):
        return model.get_projected_patch_feats(images)
    raise AttributeError("Model must expose get_pooled_feats() or get_projected_patch_feats().")


def encode_concept_maps(model, autoencoder, images, masks, standard_sae_image_topk=None):
    dense_feats = get_dense_feature_maps(model, images)
    batch_size, _, height, width = dense_feats.shape
    dense_feats_flat = dense_feats.flatten(start_dim=2).permute(0, 2, 1)
    encoded = autoencoder.encode(dense_feats_flat)
    if isinstance(encoded, tuple):
        encoded = encoded[0]
    concept_maps = encoded.permute(0, 2, 1).reshape(batch_size, encoded.shape[-1], height, width)
    concept_maps = keep_topk_concepts_per_image(concept_maps, standard_sae_image_topk)
    return F.interpolate(concept_maps, (masks.shape[2], masks.shape[3]), mode="bilinear", align_corners=False)


def energy_threshold_batched(attributions, alpha, eps=1e-8):
    """Independent 90% cumulative-energy threshold per concept (paper App. A.1): a pixel
    can survive in more than one concept's thresholded mask, since each concept's own
    heatmap is thresholded on its own normalized energy, not via a shared/global cutoff."""
    flat = attributions.clamp_min(0).flatten(start_dim=1)
    sums = flat.sum(dim=1, keepdim=True)
    valid = sums.squeeze(1) >= eps
    normalized = flat / sums.clamp_min(eps)

    sorted_vals, _ = torch.sort(normalized, dim=1, descending=True)
    cumsum = torch.cumsum(sorted_vals, dim=1)
    cutoff = (cumsum >= alpha * cumsum[:, -1:].clamp_min(eps)).to(torch.int64).argmax(dim=1)
    sigma = sorted_vals.gather(1, cutoff.unsqueeze(1))

    thresholded = torch.where(normalized >= sigma, normalized, torch.zeros_like(normalized))
    thresholded = thresholded / thresholded.sum(dim=1, keepdim=True).clamp_min(eps)
    thresholded[~valid] = 0
    return thresholded.view_as(attributions), valid


def dilate_masks(masks):
    """3x3 max-pool dilation applied to ground-truth label masks before every
    IoU/impurity computation (paper App. A.1)."""
    if masks.numel() == 0:
        return masks
    return F.max_pool2d(masks.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1).long().float()


def build_label_masks(mask_2d, args, num_labels, device):
    labels = []
    masks = []
    for label in torch.unique(mask_2d).tolist():
        label = int(label)
        if label == args.ignore_label or label < 0 or label >= num_labels:
            continue
        if not args.include_background and args.background_label >= 0 and label == args.background_label:
            continue
        labels.append(label)
        masks.append(mask_2d == label)

    if not labels:
        return torch.empty(0, dtype=torch.long, device=device), torch.empty(0, *mask_2d.shape, device=device)

    labels = torch.tensor(labels, dtype=torch.long, device=device)
    masks = torch.stack(masks).float().to(device, non_blocking=True)
    return labels, masks


def build_purity_masks(mask_2d, labels, label_masks, args, device):
    if (
        not args.add_background_to_purity
        or args.exclude_background_from_purity
        or not (0 <= args.background_label < args.num_labels)
    ):
        return label_masks
    if labels.numel() > 0 and bool((labels == args.background_label).any().item()):
        return label_masks
    background_mask = (mask_2d == args.background_label).float().to(device, non_blocking=True).unsqueeze(0)
    return torch.cat([label_masks, background_mask], dim=0)


def compute_fast_metrics_for_image(concept_masks, label_ids, label_masks, purity_masks, num_labels, percentile, chunk_size):
    """Consistency (paper Eq. A.3) counts an image whenever the concept or the label is
    present: a label with an inactive concept (or vice versa) contributes an IoU of 0,
    and only pairs where neither is present are skipped (-1)."""
    device = concept_masks.device
    num_concepts = concept_masks.shape[0]

    part_confidence = torch.zeros(num_concepts, num_labels)
    consistent_iou = torch.full((num_concepts, num_labels), -1.0)
    consistent_local_coverage = torch.full((num_concepts, num_labels), -1.0)
    entropies = torch.full((num_concepts,), -1.0)

    gt_flat = label_masks.flatten(start_dim=1)
    dilated_gt_flat = dilate_masks(label_masks).flatten(start_dim=1)
    purity_flat = dilate_masks(purity_masks).flatten(start_dim=1)
    label_area = dilated_gt_flat.sum(dim=1)

    for start in range(0, num_concepts, chunk_size):
        end = min(start + chunk_size, num_concepts)
        chunk = concept_masks[start:end]
        thresholded, valid = energy_threshold_batched(chunk, percentile)
        thresholded_flat = thresholded.flatten(start_dim=1)
        concept_binary_flat = (thresholded_flat > 0).float()
        concept_area = concept_binary_flat.sum(dim=1)

        chunk_part_confidence = torch.zeros(end - start, num_labels, device=device)
        chunk_consistent_iou = torch.full((end - start, num_labels), -1.0, device=device)
        chunk_local_coverage = torch.full((end - start, num_labels), -1.0, device=device)

        chunk_consistent_iou[valid] = 0
        chunk_local_coverage[valid] = 0

        label_overlap = thresholded_flat @ gt_flat.T
        chunk_part_confidence[:, label_ids] = label_overlap

        dilated_overlap = concept_binary_flat @ dilated_gt_flat.T
        union = concept_area[:, None] + label_area[None, :] - dilated_overlap
        iou_values = dilated_overlap / union.clamp_min(1e-8)
        chunk_consistent_iou[:, label_ids] = iou_values

        weighted_overlap = thresholded_flat @ dilated_gt_flat.T
        local_coverage_values = (
            dilated_overlap + concept_area[:, None] * weighted_overlap
        ) / (concept_area[:, None] + label_area[None, :]).clamp_min(1e-8)
        chunk_local_coverage[:, label_ids] = local_coverage_values

        purity_probs = thresholded_flat @ purity_flat.T
        purity_sum = purity_probs.sum(dim=1)
        entropy_valid = valid & (purity_sum > 1e-8)
        chunk_entropies = torch.full((end - start,), -1.0, device=device)
        if entropy_valid.any():
            normalized_probs = purity_probs[entropy_valid] / purity_sum[entropy_valid, None].clamp_min(1e-8)
            chunk_entropies[entropy_valid] = -torch.sum(
                normalized_probs * torch.log(normalized_probs + 1e-8),
                dim=1,
            )

        part_confidence[start:end] = chunk_part_confidence.cpu()
        consistent_iou[start:end] = chunk_consistent_iou.cpu()
        consistent_local_coverage[start:end] = chunk_local_coverage.cpu()
        entropies[start:end] = chunk_entropies.cpu()

    return part_confidence, consistent_iou, consistent_local_coverage, entropies


def save_metrics(
    data_dir,
    percentile,
    background_suffix,
    iou_mean_values,
    local_coverage_mean_values,
    entropies_mean_values,
    consistency_confidence_indices,
    consistency_confidence,
    consistency_entropy,
    part_confidence,
    num_img_activations,
    sum_img_activations,
    mean_consistent_iou,
    mean_consistent_local_coverage,
):
    os.makedirs(data_dir, exist_ok=True)
    percentile = str(int(percentile * 100))
    torch.save(iou_mean_values, osp.join(data_dir, f"part_IoU{percentile}{background_suffix}.pt"))
    torch.save(local_coverage_mean_values, osp.join(data_dir, f"local_coverage{percentile}{background_suffix}.pt"))
    torch.save(entropies_mean_values, osp.join(data_dir, f"pureness{percentile}{background_suffix}.pt"))
    torch.save(
        consistency_confidence_indices,
        osp.join(data_dir, f"consistency_confidence_indices{percentile}{background_suffix}.pt"),
    )
    torch.save(consistency_confidence, osp.join(data_dir, f"consistency_confidence{percentile}{background_suffix}.pt"))
    torch.save(consistency_entropy, osp.join(data_dir, f"consistency_entropy{percentile}{background_suffix}.pt"))
    torch.save(part_confidence, osp.join(data_dir, f"part_confidence{percentile}{background_suffix}.pt"))
    torch.save(num_img_activations, osp.join(data_dir, "num_img_activations.pt"))
    torch.save(sum_img_activations, osp.join(data_dir, "sum_img_activations.pt"))
    torch.save(mean_consistent_iou, osp.join(data_dir, f"consistent_iou{percentile}{background_suffix}.pt"))
    torch.save(
        mean_consistent_local_coverage,
        osp.join(data_dir, f"consistent_local_coverage{percentile}{background_suffix}.pt"),
    )


def main():
    parser = arg_parser.get_default_parser()
    parser.add_argument("--dataset", type=str, required=True, choices=["partimagenet", "coco_stuff"],
                         help="Which benchmark to evaluate concepts on.")
    parser.add_argument("--percentile", type=float, default=0.90)
    parser.add_argument("--background_label", type=int, default=None,
                         help="Defaults to 40 for partimagenet, 0 for coco_stuff.")
    parser.add_argument("--include_background", action="store_true", default=False)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--concept_chunk_size", type=int, default=1024)
    parser.add_argument("--standard_sae_image_topk", type=int, default=64)
    parser.add_argument("--disable_standard_sae_image_topk", action="store_true", default=False)
    parser.add_argument(
        "--add_background_to_purity", action="store_true", default=True,
        help="Include the background label in impurity/pureness, matching the paper's reported metrics.",
    )
    parser.add_argument(
        "--exclude_background_from_purity", action="store_true", default=False,
        help="Opt out of adding background to impurity/pureness.",
    )

    # --dataset partimagenet
    parser.add_argument("--partimagenet_root", type=str, default=None,
                         help="Path to the PartImageNet_Seg/PartImageNet root (required for --dataset partimagenet).")
    parser.add_argument("--partimagenet_split", type=str, default="val")
    parser.add_argument("--num_part_labels", type=int, default=41)

    # --dataset coco_stuff
    parser.add_argument("--coco_root", type=str, default=None,
                         help="Path to the COCO-Stuff root (required for --dataset coco_stuff; see README).")
    parser.add_argument("--coco_split", type=str, default="val2017")
    parser.add_argument("--img_subdir", type=str, default=None)
    parser.add_argument("--ann_subdir", type=str, default=None)
    parser.add_argument("--seg_map_suffix", type=str, default="_labelTrainIds.png")
    parser.add_argument("--num_labels", type=int, default=171)
    parser.add_argument("--ignore_label", type=int, default=255)
    parser.add_argument("--label_offset", type=int, default=0)
    parser.add_argument(
        "--old_coco_label_mode",
        action="store_true",
        default=False,
        help=(
            "Match the COCO-Stuff setup used for the paper's reported numbers: stuffthingmaps "
            "masks, uint8 +1 label wrap so raw 255 becomes background label 0, 183 labels, and "
            "no ignore label."
        ),
    )
    args = parser.parse_args()

    if args.dataset == "partimagenet":
        if args.partimagenet_root is None:
            parser.error("--partimagenet_root is required for --dataset partimagenet")
        if args.background_label is None:
            args.background_label = 40
        args.num_labels = args.num_part_labels
        args.ignore_label = -1
        metrics_subdir = "part_imagenet"
    else:
        if args.coco_root is None:
            parser.error("--coco_root is required for --dataset coco_stuff")
        if args.background_label is None:
            args.background_label = 0
        if args.old_coco_label_mode:
            args.ann_subdir = args.ann_subdir or osp.join("stuffthingmaps", args.coco_split)
            args.seg_map_suffix = ".png" if args.seg_map_suffix == "_labelTrainIds.png" else args.seg_map_suffix
            args.num_labels = 183
            args.ignore_label = -1
            args.background_label = 0
        metrics_subdir = "coco_stuff"

    common_init(args, disable_make_dirs=True)

    model, _ = get_img_model(args)
    model.eval()

    base_path = osp.join(args.save_dir_sae_ckpts["img"], args.save_suffix) + args.config_name + "/trainer_0"
    print(f"Loading autoencoder from {base_path}")
    autoencoder, ae_config = load_dictionary(base_path, args.device)
    autoencoder.eval()
    standard_sae_image_topk = None
    if is_standard_sae(args, ae_config) and not args.disable_standard_sae_image_topk:
        standard_sae_image_topk = args.standard_sae_image_topk
        print(f"Standard SAE detected: keeping top {standard_sae_image_topk} concepts per image.")

    image_transform, mask_transform = get_clip_like_transforms_v2()
    if args.dataset == "partimagenet":
        dataset = PartImageNetDataset(
            args.partimagenet_root,
            split=args.partimagenet_split,
            transform=image_transform,
            mask_transform=mask_transform,
        )
    else:
        dataset = COCOStuffDataset(
            args.coco_root,
            split=args.coco_split,
            img_subdir=args.img_subdir,
            ann_subdir=args.ann_subdir,
            seg_map_suffix=args.seg_map_suffix,
            ignore_label=args.ignore_label,
            label_offset=args.label_offset,
            label_wrap_offset=1 if args.old_coco_label_mode else 0,
            transform=image_transform,
            mask_transform=mask_transform,
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    num_concepts = infer_num_concepts(autoencoder)
    num_labels = args.num_labels
    device = args.device
    background_suffix = "with_background" if args.include_background else "no_background"

    entropy_sum = torch.zeros(num_concepts)
    entropy_count = torch.zeros(num_concepts)
    part_confidence_sum = torch.zeros(num_concepts, num_labels)
    iou_sum = torch.zeros(num_concepts, num_labels)
    iou_count = torch.zeros(num_concepts, num_labels)
    local_coverage_sum = torch.zeros(num_concepts, num_labels)
    local_coverage_count = torch.zeros(num_concepts, num_labels)
    max_iou_by_label_sum = torch.zeros(num_labels)
    max_local_coverage_by_label_sum = torch.zeros(num_labels)
    num_img_activations = torch.zeros(num_concepts)
    sum_img_activations = torch.zeros(num_concepts)
    num_labeled_images = torch.zeros(num_labels, dtype=torch.int64)

    seen_images = 0
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"{args.dataset} concept metrics"):
            if args.max_images is not None and seen_images >= args.max_images:
                break

            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"]
            concept_maps_batch = encode_concept_maps(
                model,
                autoencoder,
                images,
                masks,
                standard_sae_image_topk=standard_sae_image_topk,
            )

            for batch_idx in range(images.shape[0]):
                if args.max_images is not None and seen_images >= args.max_images:
                    break

                mask_2d = masks[batch_idx, 0]
                concept_masks = concept_maps_batch[batch_idx]
                label_ids, label_masks = build_label_masks(mask_2d, args, num_labels, device)
                if label_ids.numel() == 0:
                    seen_images += 1
                    continue

                num_labeled_images[label_ids.cpu()] += 1
                purity_masks = build_purity_masks(mask_2d, label_ids, label_masks, args, device)

                img_part_confidence, img_consistent_iou, img_consistent_local_coverage, img_entropies = (
                    compute_fast_metrics_for_image(
                        concept_masks,
                        label_ids,
                        label_masks,
                        purity_masks,
                        num_labels,
                        args.percentile,
                        args.concept_chunk_size,
                    )
                )

                valid_entropy = img_entropies != -1
                entropy_sum[valid_entropy] += img_entropies[valid_entropy]
                entropy_count[valid_entropy] += 1

                active = (concept_masks.sum(dim=(1, 2)) > 0).cpu()
                num_img_activations += active.int()
                concept_sum = concept_masks.sum()
                if concept_sum != 0:
                    sum_img_activations += (concept_masks / concept_sum).sum(dim=(1, 2)).cpu()

                part_confidence_sum += img_part_confidence

                iou_mask = img_consistent_iou != -1
                iou_sum += img_consistent_iou * iou_mask.float()
                iou_count += iou_mask.float()
                max_iou_by_label_sum += (img_consistent_iou * iou_mask.float()).max(dim=0).values

                lc_mask = img_consistent_local_coverage != -1
                local_coverage_sum += img_consistent_local_coverage * lc_mask.float()
                local_coverage_count += lc_mask.float()
                max_local_coverage_by_label_sum += (
                    img_consistent_local_coverage * lc_mask.float()
                ).max(dim=0).values

                seen_images += 1

            del images, masks, concept_maps_batch

    entropies_mean_values = entropy_sum / entropy_count.clamp_min(1)
    entropies_mean_values[entropy_count == 0] = float("nan")
    part_confidence = part_confidence_sum / num_img_activations.unsqueeze(1).repeat((1, num_labels)).clamp_min(1)
    consistency_confidence, consistency_confidence_indices = part_confidence.max(dim=1)
    consistency_entropy = -torch.sum(part_confidence * torch.log(part_confidence + 1e-10), dim=1)
    mean_consistent_iou = iou_sum / iou_count.clamp_min(1)
    mean_consistent_iou[iou_count == 0] = float("nan")
    mean_consistent_local_coverage = local_coverage_sum / local_coverage_count.clamp_min(1)
    mean_consistent_local_coverage[local_coverage_count == 0] = float("nan")
    iou_mean_values = max_iou_by_label_sum / num_labeled_images.clamp_min(1)
    iou_mean_values[num_labeled_images == 0] = float("nan")
    local_coverage_mean_values = max_local_coverage_by_label_sum / num_labeled_images.clamp_min(1)
    local_coverage_mean_values[num_labeled_images == 0] = float("nan")

    if args.output_dir is None:
        data_dir = osp.join(
            config.analysis_dir,
            "task_agnosticity",
            args.sae_dataset,
            args.img_enc_name_for_saving,
            args.config_name,
            metrics_subdir,
        )
    else:
        data_dir = args.output_dir

    save_metrics(
        data_dir,
        args.percentile,
        background_suffix,
        iou_mean_values,
        local_coverage_mean_values,
        entropies_mean_values,
        consistency_confidence_indices,
        consistency_confidence,
        consistency_entropy,
        part_confidence,
        num_img_activations,
        sum_img_activations,
        mean_consistent_iou,
        mean_consistent_local_coverage,
    )

    min_images_hint = 5 if args.dataset == "partimagenet" else 20
    active_above_hint = int((num_img_activations >= min_images_hint).sum().item())
    print(f"Saved {args.dataset} concept metrics to {data_dir}")
    print(f"Concepts with at least {min_images_hint} activating images: {active_above_hint}/{num_concepts}")


if __name__ == "__main__":
    main()

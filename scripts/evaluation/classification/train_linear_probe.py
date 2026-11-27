"""
Linear-probe classification on CFM concepts (paper Fig. 6 / App. B.5).

Pools the SAE concept activations of each image over its patches (max, mean, or
concatenated mean+max), trains a linear classifier with an L1 penalty on its weights,
selects the epoch with the best accuracy on the held-out 10% split (train_val), and
reports top-1/top-5 accuracy on the validation set.

Requires the dense patch features precomputed by scripts/save_dense_features.py
(train.dat, train_val.dat, val.dat and the label files).
"""

import copy
import os
import os.path as osp
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm

from cfm import arg_parser
from cfm.utils import common_init
from dictionary_learning.utils import load_dictionary


def load_memmap_with_metadata(data_path):
    with open(data_path + ".meta", "rb") as f:
        metadata = pickle.load(f)
    dtype = np.dtype(metadata["dtype"].split(".")[-1].rstrip("'>"))
    return np.memmap(data_path, dtype=dtype, mode="r", shape=tuple(metadata["shape"]))


class ActivationDataset(Dataset):
    def __init__(self, feat_path):
        self.memmap = load_memmap_with_metadata(feat_path)

    def __len__(self):
        return self.memmap.shape[0]

    def __getitem__(self, idx):
        return torch.as_tensor(self.memmap[idx].copy(), dtype=torch.float32)


def encode_concepts(x, autoencoder, dict_class, use_threshold):
    """Patch-wise concept activations [B, patches, concepts]. Without the threshold
    learned during BatchTopK training, the raw ReLU encoder activations are used."""
    if use_threshold:
        return autoencoder.encode(x)
    if dict_class == "AutoEncoder":
        return autoencoder.encode(x)
    if dict_class in {"BatchTopKSAE", "AutoEncoderTopK"}:
        return F.relu(autoencoder.encoder(x - autoencoder.b_dec))
    if dict_class == "MatryoshkaBatchTopKSAE":
        return F.relu((x - autoencoder.b_dec) @ autoencoder.W_enc + autoencoder.b_enc)
    raise ValueError(f"Unsupported SAE dict_class: {dict_class}")


def pool_concepts(concepts, aggregation):
    if aggregation == "max":
        return concepts.max(dim=1).values
    if aggregation == "mean":
        return concepts.mean(dim=1)
    if aggregation == "mean_max":
        return torch.cat([concepts.max(dim=1).values, concepts.mean(dim=1)], dim=1)
    raise ValueError(f"Unsupported aggregation: {aggregation}")


@torch.no_grad()
def precompute_pooled_concepts(feat_path, autoencoder, dict_class, args, split_name):
    dataset = ActivationDataset(feat_path)
    loader = DataLoader(dataset, batch_size=1024, shuffle=False, num_workers=4, pin_memory=True)
    pooled = None
    start = 0
    for batch in tqdm(loader, desc=f"Pooling {split_name} concepts"):
        concepts = encode_concepts(batch.to(args.device, non_blocking=True), autoencoder, dict_class, args.use_threshold)
        batch_pooled = pool_concepts(concepts, args.probe_aggregation_method).cpu()
        if pooled is None:
            # Preallocated so the pooled features are never held twice in RAM.
            pooled = torch.empty((len(dataset), batch_pooled.shape[1]), dtype=torch.float32)
        pooled[start:start + batch_pooled.shape[0]] = batch_pooled
        start += batch_pooled.shape[0]
    return pooled


def load_labels(path):
    return torch.from_numpy(np.array(load_memmap_with_metadata(path))).long()


@torch.no_grad()
def evaluate(model, loader, num_classes, sparsity_lambda, device):
    model.eval()
    top1 = torchmetrics.classification.MulticlassAccuracy(num_classes=num_classes, top_k=1, average="micro").to(device)
    top5 = torchmetrics.classification.MulticlassAccuracy(num_classes=num_classes, top_k=5, average="micro").to(device)
    total_loss, total_batches = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = F.cross_entropy(out, y) + sparsity_lambda * model.weight.abs().mean()
        total_loss += loss.item()
        total_batches += 1
        top1.update(out, y)
        top5.update(out, y)
    model.train()
    return total_loss / total_batches, top1.compute().item(), top5.compute().item()


def main():
    parser = arg_parser.get_default_parser()
    args = parser.parse_args()
    common_init(args)

    aggregation_name = args.probe_aggregation_method + ("" if args.use_threshold else "_no_threshold")
    print(f"Probe on {args.probe_dataset} with {aggregation_name} pooling, config {args.probe_config_name}")

    base_path = osp.join(args.save_dir_sae_ckpts["img"], args.save_suffix) + args.config_name + "/trainer_0"
    print(f"Loading autoencoder from {base_path}")
    autoencoder, ae_config = load_dictionary(base_path, args.device)
    autoencoder.eval()
    dict_class = ae_config["trainer"]["dict_class"]
    dict_class = dict_class if isinstance(dict_class, str) else dict_class.__name__

    feat_dir = args.probe_data_dir_activations["img"]
    label_dir = args.probe_labels_dir["img"]
    splits = {
        "train": ("train.dat", "labels_train.dat"),
        "train_val": ("train_val.dat", "labels_train_val.dat"),
        "val": ("val.dat", "all_labels_val.dat"),
    }
    loaders = {}
    for split, (feat_file, label_file) in splits.items():
        x = precompute_pooled_concepts(osp.join(feat_dir, feat_file), autoencoder, dict_class, args, split)
        y = load_labels(osp.join(label_dir, label_file))
        assert len(x) == len(y), f"{split}: {len(x)} features but {len(y)} labels"
        loaders[split] = DataLoader(TensorDataset(x, y), batch_size=args.probe_train_bs,
                                    shuffle=(split == "train"), pin_memory=True)
    del autoencoder

    num_classes = args.probe_nclasses
    num_inputs = loaders["train"].dataset.tensors[0].shape[1]
    model = nn.Linear(num_inputs, num_classes, bias=False).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.probe_lr)
    sparsity_lambda = args.probe_sparsity_loss_lambda if args.probe_sparsity_loss == "L1" else 0.0

    best_val_acc, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, args.probe_epochs + 1):
        for x, y in tqdm(loaders["train"], desc=f"Epoch {epoch}", leave=False):
            x, y = x.to(args.device, non_blocking=True), y.to(args.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y) + sparsity_lambda * model.weight.abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        _, val_acc, _ = evaluate(model, loaders["train_val"], num_classes, sparsity_lambda, args.device)
        print(f"Epoch {epoch}: held-out accuracy {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc, best_state, best_epoch = val_acc, copy.deepcopy(model.state_dict()), epoch

    model.load_state_dict(best_state)
    _, test_top1, test_top5 = evaluate(model, loaders["val"], num_classes, sparsity_lambda, args.device)
    print(f"Best epoch {best_epoch}: held-out top-1 {best_val_acc:.4f}, "
          f"{args.probe_dataset} val top-1 {test_top1:.4f}, top-5 {test_top5:.4f}")

    # Same location and format as the checkpoints loaded by cfm.method_utils.MethodCFM.get_classifier_weights.
    run_name = f"{args.probe_config_name}_{aggregation_name}"
    save_dir = osp.join(args.probe_cs_save_dir, run_name, "on_concepts_ckpts")
    os.makedirs(save_dir, exist_ok=True)
    save_path = osp.join(save_dir, f"on_concepts_final_{run_name}.pt")
    torch.save({"model": best_state, "epoch": best_epoch, "val_acc_top1": best_val_acc,
                "test_acc_top1": test_top1, "test_acc_top5": test_top5}, save_path)
    print(f"Saved probe to {save_path}")


if __name__ == "__main__":
    main()

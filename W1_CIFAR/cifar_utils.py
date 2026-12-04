"""
Shared experimental utilities for Assessment 1 (Ex 1 & 2).

Ensures controlled parity and reproducibility across models:
Fixed random seeding and deterministic CUDA behaviour
Stratified 80/20 train/validation split persisted to JSON
Leakage-free RGB channel standardisation computed strictly on the training subset
Automated verification of the exact trainable-layer count constraint
Consistent training, validation-loss checkpointing, evaluation, and plotting
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch (CUDA, MPS, or CPU)."""
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

    # warn_only=True prevents crashes on MPS/CPU ops that lack deterministic kernels
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device() -> torch.device:
    """Select CUDA GPU, Apple Silicon MPS, or CPU automatically."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_device_name(device: torch.device) -> str:
    """Return a clean human-readable device name for logging and reports."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(0)
    if device.type == "mps":
        return "Apple Silicon GPU (MPS)"
    return "CPU"

def _build_or_load_split_config(
    raw_train_dataset: datasets.CIFAR10,
    split_config_path: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Dict:
    """
    Create a deterministic stratified train/val split and compute RGB normalisation
    statistics strictly on the training subset. If split_config_path already exists,
    load and verify it so all exercises use bit-identical partitions.
    """
    if split_config_path.exists():
        with split_config_path.open("r", encoding="utf-8") as f:
            config = json.load(f)
        assert config["seed"] == seed, (
            f"Saved split seed ({config['seed']}) does not match requested seed ({seed})."
        )
        assert abs(config["val_ratio"] - val_ratio) < 1e-9, (
            f"Saved val_ratio ({config['val_ratio']}) does not match requested ({val_ratio})."
        )
        return config

    targets = np.asarray(raw_train_dataset.targets)
    classes = list(raw_train_dataset.classes)
    rng = np.random.default_rng(seed)

    train_indices: List[int] = []
    val_indices: List[int] = []

    for class_id in range(len(classes)):
        class_idx = np.where(targets == class_id)[0]
        rng.shuffle(class_idx)
        n_val = int(round(len(class_idx) * val_ratio))
        val_indices.extend(class_idx[:n_val].tolist())
        train_indices.extend(class_idx[n_val:].tolist())

    # Sort stored indices for clean auditing; DataLoader handles epoch shuffling.
    train_indices.sort()
    val_indices.sort()

    # Integrity checks: disjoint partitions summing to the full 50,000 CIFAR-10 train set
    assert set(train_indices).isdisjoint(set(val_indices)), "Train/val split overlap detected."
    assert len(train_indices) + len(val_indices) == len(targets), "Split size mismatch."

    # Compute per-channel RGB mean and std strictly on the training subset (no leakage)
    train_images = raw_train_dataset.data[train_indices].astype(np.float64) / 255.0
    mean = train_images.mean(axis=(0, 1, 2)).tolist()
    std = train_images.std(axis=(0, 1, 2)).tolist()

    config = {
        "dataset": "CIFAR-10",
        "seed": seed,
        "val_ratio": val_ratio,
        "num_train": len(train_indices),
        "num_val": len(val_indices),
        "class_names": classes,
        "mean": mean,
        "std": std,
        "train_indices": train_indices,
        "val_indices": val_indices,
    }

    split_config_path.parent.mkdir(parents=True, exist_ok=True)
    with split_config_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    return config

def get_cifar10_loaders(
    data_dir: str | Path = "data",
    outputs_dir: str | Path = "outputs",
    batch_size: int = 64,
    val_ratio: float = 0.2,
    seed: int = 42,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """
    Prepare CIFAR-10 train, validation, and isolated test DataLoaders using identical
    stratified partitions and training-split channel standardisation.

    num_workers=0 is used by default for clean, deterministic execution in
    Windows Jupyter environments.
    """
    data_path = Path(data_dir)
    outputs_path = Path(outputs_dir)
    split_config_path = outputs_path / "split_config.json"

    # Load raw training partition once to build/verify split & normalisation stats
    raw_train = datasets.CIFAR10(root=data_path, train=True, download=True)
    split_config = _build_or_load_split_config(
        raw_train_dataset=raw_train,
        split_config_path=split_config_path,
        val_ratio=val_ratio,
        seed=seed,
    )

    mean = split_config["mean"]
    std = split_config["std"]
    train_indices = split_config["train_indices"]
    val_indices = split_config["val_indices"]

    # Identical preprocessing transform across train, validation, and test
    standard_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    full_train_dataset = datasets.CIFAR10(
        root=data_path, train=True, download=False, transform=standard_transform
    )
    test_dataset = datasets.CIFAR10(
        root=data_path, train=False, download=True, transform=standard_transform
    )

    train_subset = Subset(full_train_dataset, train_indices)
    val_subset = Subset(full_train_dataset, val_indices)

    # Verify per-class stratification counts
    all_targets = np.asarray(full_train_dataset.targets)
    train_class_counts = np.bincount(all_targets[train_indices], minlength=10).tolist()
    val_class_counts = np.bincount(all_targets[val_indices], minlength=10).tolist()
    test_class_counts = np.bincount(np.asarray(test_dataset.targets), minlength=10).tolist()

    pin_memory = torch.cuda.is_available()
    loader_generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    metadata = {
        "seed": seed,
        "val_ratio": val_ratio,
        "batch_size": batch_size,
        "num_train": len(train_subset),
        "num_val": len(val_subset),
        "num_test": len(test_dataset),
        "class_names": split_config["class_names"],
        "mean": mean,
        "std": std,
        "train_class_counts": train_class_counts,
        "val_class_counts": val_class_counts,
        "test_class_counts": test_class_counts,
        "split_config_path": str(split_config_path),
    }
    return train_loader, val_loader, test_loader, metadata

def summarize_trainable_layers(
    model: nn.Module, expected_trainable_layers: int = 3
) -> Dict:
    """
    Inspect all leaf modules in the model, verify the exact number of trainable layers,
    print a formatted layer-by-layer summary, and return structured parameter counts.
    """
    layer_details = []
    trainable_layer_count = 0
    total_trainable_params = 0
    total_params = 0

    for name, module in model.named_modules():
        # Inspect leaf modules only to avoid double-counting containers
        if len(list(module.children())) > 0:
            continue

        mod_total = sum(p.numel() for p in module.parameters(recurse=False))
        mod_trainable = sum(
            p.numel() for p in module.parameters(recurse=False) if p.requires_grad
        )
        total_params += mod_total
        total_trainable_params += mod_trainable

        is_trainable = mod_trainable > 0
        if is_trainable:
            trainable_layer_count += 1

        layer_details.append(
            {
                "name": name,
                "type": module.__class__.__name__,
                "trainable": is_trainable,
                "trainable_params": mod_trainable,
                "total_params": mod_total,
            }
        )

    assert trainable_layer_count == expected_trainable_layers, (
        f"Expected exactly {expected_trainable_layers} trainable layers, "
        f"but found {trainable_layer_count}."
    )

    print(f"{'Layer Name':<20} {'Module Type':<18} {'Trainable?':<12} {'Trainable Params':>16}")
    print("-" * 70)
    for item in layer_details:
        flag = "Yes" if item["trainable"] else "No"
        print(
            f"{item['name']:<20} {item['type']:<18} {flag:<12} {item['trainable_params']:>16,}"
        )
    print("-" * 70)
    print(f"Verified Trainable Layers : {trainable_layer_count} (required: {expected_trainable_layers})")
    print(f"Total Trainable Parameters: {total_trainable_params:,}")

    return {
        "trainable_layer_count": trainable_layer_count,
        "total_trainable_params": total_trainable_params,
        "total_params": total_params,
        "layers": layer_details,
    }

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Run one training epoch and return sample-weighted (loss, accuracy_percent)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    # Non-blocking host->device copies are only safe on CUDA; on Apple MPS they can
    # race with the next batch and silently corrupt images/labels.
    non_blocking = device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate model in eval mode without gradients; return (loss, accuracy_percent)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    # Non-blocking host->device copies are only safe on CUDA; on Apple MPS they can
    # race with the next batch and silently corrupt images/labels.
    non_blocking = device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

    avg_loss = running_loss / total
    avg_acc = 100.0 * correct / total
    return avg_loss, avg_acc


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    checkpoint_path: str | Path,
) -> Dict:
    """
    Train model for a fixed number of epochs, logging training and validation metrics
    each epoch and saving the checkpoint with the lowest validation loss.
    """
    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epoch_time_sec": [],
    }

    best_val_loss = float("inf")
    best_epoch = -1
    best_val_acc = 0.0

    total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        epoch_time = time.perf_counter() - epoch_start

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["epoch_time_sec"].append(epoch_time)

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)
            marker = " * (best val_loss)"

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:6.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:6.2f}% | "
            f"Time: {epoch_time:.2f}s{marker}"
        )

    total_time = time.perf_counter() - total_start
    print(
        f"\nTraining complete in {total_time:.2f}s | "
        f"Best Epoch: {best_epoch} (Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc:.2f}%)"
    )

    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "total_train_time_sec": total_time,
        "checkpoint_path": str(ckpt_path),
    }

def plot_loss_curves(
    history: Dict,
    best_epoch: int,
    title: str,
    save_path: str | Path,
) -> None:
    """Plot and save training vs. validation loss across epochs."""
    epochs = history["epoch"]
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]

    best_idx = best_epoch - 1
    best_val = val_loss[best_idx]

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(epochs, train_loss, label="Training Loss", linewidth=2, marker="o", markersize=3)
    ax.plot(epochs, val_loss, label="Validation Loss", linewidth=2, marker="s", markersize=3)

    ax.axvline(
        best_epoch,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        label=f"Best Val Loss (Epoch {best_epoch}: {best_val:.4f})",
    )
    ax.scatter([best_epoch], [best_val], color="red", zorder=5, s=45)

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax.set_xticks(range(1, len(epochs) + 1, max(1, len(epochs) // 10)))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True)
    fig.tight_layout()

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved loss plot to: {out_path}")


def save_results_json(results: Dict, save_path: str | Path) -> None:
    """Persist structured experiment metrics to JSON for reproducible comparison."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved structured results to: {out_path}")
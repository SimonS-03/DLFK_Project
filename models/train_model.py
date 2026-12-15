"""Train a single-label classifier for feature-suppression experiments."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from uuid import uuid4

import numpy as np
import timm
import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from data.datasets import (
    DATASET_REGISTRY, DatasetInfo, build_eval_transform, build_train_transform,
    get_dataloader, get_dataset_info,
)
from models.load_pretrained_models import load_model

SMOKE_BATCHES = 2
SCHEDULER_SETTINGS = {"T_0": 10, "T_mult": 1, "eta_min": 0.0}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    single_label = [name for name, info in DATASET_REGISTRY.items() if info.task == "multiclass"]
    parser.add_argument("--dataset", required=True, choices=single_label, type=str.lower)
    parser.add_argument("--architecture", choices=("resnet50", "densenet121"), default="resnet50")
    parser.add_argument("--initialization", choices=("scratch", "imagenet"), default="scratch")
    parser.add_argument("--epochs", type=int, help="Defaults to 100 for ImageNet, 50 for scratch")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", "--lr", type=float, help="Defaults to 1e-5 for ImageNet, 1e-3 for scratch")
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--device", type=torch.device, default="cpu")
    parser.add_argument("--training-seed", "--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models" / "trained_models")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--download", action="store_true", help="Allow dataset downloads")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true", help="Run one epoch with at most two batches per split")
    parser.add_argument("--synthetic-data", action="store_true", help="Use generated images and labels for a smoke test")
    args = parser.parse_args()

    finetune = args.initialization == "imagenet"
    if finetune and args.architecture != "resnet50":
        parser.error("--initialization imagenet requires --architecture resnet50")
    if args.synthetic_data and not args.smoke_test:
        parser.error("--synthetic-data requires --smoke-test")
    if args.epochs is None:
        args.epochs = 100 if finetune else 50
    if args.learning_rate is None:
        args.learning_rate = 1e-5 if finetune else 1e-3
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("--epochs and --batch-size must be positive and --num-workers must be nonnegative")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be positive and finite")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be nonnegative and finite")
    if not 0 <= args.training_seed < 2**32:
        parser.error("--training-seed must be between 0 and 2**32 - 1")
    if args.smoke_test:
        args.epochs = 1
        args.batch_size = min(args.batch_size, 2)
    return args


def initialize_model(args: argparse.Namespace, info: DatasetInfo) -> tuple[nn.Module, dict, dict]:
    preprocessing = {
        "image_size": info.image_size,
        "mean": info.mean,
        "std": info.std,
        "normalize": True,
        "center_crop": info.name == "imagenet",
    }
    if args.initialization == "scratch":
        model = timm.create_model(args.architecture, pretrained=False, num_classes=info.num_classes)
        return model, {"mode": "scratch"}, preprocessing

    try:
        model, checkpoint, source_preprocessing = load_model("imagenet", allow_download=False)
    except FileNotFoundError as error:
        raise SystemExit(f"ImageNet initialization requires the local timm/resnet50.tv_in1k checkpoint. {error}") from error
    model.reset_classifier(info.num_classes)
    model.requires_grad_(True)
    preprocessing.update(mean=source_preprocessing["mean"], std=source_preprocessing["std"])
    initialization = {
        "mode": "imagenet",
        "repo_id": checkpoint["repo_id"],
        "revision": checkpoint["revision"],
        "weights_path": checkpoint["weights_path"],
    }
    return model, initialization, preprocessing


def make_loaders(args: argparse.Namespace, info: DatasetInfo, preprocessing: dict) -> tuple[DataLoader, DataLoader]:
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": args.device.type == "cuda",
    }
    if args.synthetic_data:
        train_transform = build_train_transform(
            **{key: value for key, value in preprocessing.items() if key != "center_crop"},
        )
        val_transform = build_eval_transform(**preprocessing)
        num_examples = SMOKE_BATCHES * args.batch_size
        fake_kwargs = {
            "size": num_examples,
            "image_size": (3, info.image_size, info.image_size),
            "num_classes": info.num_classes,
        }
        train = datasets.FakeData(**fake_kwargs, transform=train_transform)
        val = datasets.FakeData(**fake_kwargs, transform=val_transform, random_offset=num_examples)
        return DataLoader(train, shuffle=True, **loader_kwargs), DataLoader(val, **loader_kwargs)

    kwargs = {
        **loader_kwargs, **preprocessing,
        "root": args.data_root,
        "download": args.download,
        "seed": args.split_seed,
    }
    train_loader = get_dataloader(info.name, split="train", **kwargs)
    val_loader = get_dataloader(info.name, split="val", **kwargs)
    train_classes = getattr(train_loader.dataset.base_dataset, "class_to_idx", None)
    val_classes = getattr(val_loader.dataset.base_dataset, "class_to_idx", None)
    if train_classes != val_classes:
        raise ValueError("Training and validation class-to-index mappings differ.")
    return train_loader, val_loader


def describe_preprocessing(train_loader: DataLoader, val_loader: DataLoader, preprocessing: dict) -> tuple[dict, dict]:
    train_ops = train_loader.dataset.transform.transforms
    val_ops = val_loader.dataset.transform.transforms
    crop = next(op for op in train_ops if isinstance(op, transforms.RandomResizedCrop))
    flip = next(op for op in train_ops if isinstance(op, transforms.RandomHorizontalFlip))
    resize = next(op for op in val_ops if isinstance(op, transforms.Resize))
    center_crop = next((op for op in val_ops if isinstance(op, transforms.CenterCrop)), None)
    training = {
        "color_mode": "RGB",
        "random_resized_crop": {
            "size": crop.size, "scale": crop.scale, "ratio": crop.ratio,
            "interpolation": crop.interpolation.value, "antialias": crop.antialias,
        },
        "horizontal_flip_probability": flip.p,
        "normalize": preprocessing["normalize"],
        "mean": preprocessing["mean"],
        "std": preprocessing["std"],
    }
    evaluation = {
        **preprocessing,
        "color_mode": "RGB",
        "resize": {
            "size": resize.size, "interpolation": resize.interpolation.value, "antialias": resize.antialias,
        },
        "center_crop_size": center_crop.size if center_crop is not None else None,
    }
    return training, evaluation


def train_epoch(model, loader, criterion, optimizer, scheduler, device, epoch, batch_limit) -> float:
    model.train()
    steps = len(loader) if batch_limit is None else min(len(loader), batch_limit)
    if not steps:
        raise ValueError("The training split yielded no batches.")
    total_loss, total_examples = 0.0, 0
    for step, (images, targets) in enumerate(islice(loader, steps), start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.reshape(-1).to(device, dtype=torch.long, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), targets)
        batch_loss = loss.item()
        if not math.isfinite(batch_loss):
            raise RuntimeError(f"Non-finite training loss at epoch {epoch}, batch {step}.")
        loss.backward()
        optimizer.step()
        scheduler.step(epoch - 1 + step / steps)
        total_loss += batch_loss * targets.numel()
        total_examples += targets.numel()
    return total_loss / total_examples


@torch.inference_mode()
def validate(model, loader, device, num_classes, batch_limit) -> float:
    model.eval()
    counts = torch.zeros(num_classes, dtype=torch.long)
    correct = torch.zeros_like(counts)
    for images, targets in islice(loader, batch_limit):
        targets = targets.reshape(-1).long()
        predicted = model(images.to(device, non_blocking=True)).argmax(dim=1).cpu()
        counts += targets.bincount(minlength=num_classes)
        correct += targets[predicted == targets].bincount(minlength=num_classes)
    present = counts > 0
    if not present.any():
        raise ValueError("The validation split yielded no examples.")
    return (correct[present] / counts[present]).mean().item()


@torch.inference_mode()
def verify_export(info: DatasetInfo, run_dir: Path, device: torch.device, preprocessing: dict) -> None:
    model, _, loaded_preprocessing = load_model(info.name, checkpoint_dir=run_dir, device=device)
    if loaded_preprocessing != preprocessing:
        raise RuntimeError("Reloaded evaluation preprocessing differs from the training run.")
    size = loaded_preprocessing["image_size"]
    image = build_eval_transform(**loaded_preprocessing)(Image.new("RGB", (size, size)))
    logits = model(image.unsqueeze(0).to(device))
    if logits.shape != (1, info.num_classes) or not torch.isfinite(logits).all():
        raise RuntimeError(f"Expected shape (1, {info.num_classes}) and finite logits, got {tuple(logits.shape)}.")
    print(f"Smoke test reloaded {info.name} and produced {info.num_classes} finite logits.", flush=True)


def main() -> None:
    args = parse_args()
    info = get_dataset_info(args.dataset)
    random.seed(args.training_seed)
    np.random.seed(args.training_seed)
    torch.manual_seed(args.training_seed)
    args.data_root = args.data_root.expanduser().resolve()

    model, initialization, preprocessing = initialize_model(args, info)
    train_loader, val_loader = make_loaders(args, info, preprocessing)
    train_preprocess, eval_preprocess = describe_preprocessing(train_loader, val_loader, preprocessing)
    model = model.to(args.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, **SCHEDULER_SETTINGS)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = f"{info.name}-{args.architecture}-{args.initialization}-{timestamp}-{uuid4().hex[:8]}"
    run_dir = args.output_dir.expanduser().resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    batch_limit = SMOKE_BATCHES if args.smoke_test else None
    config = {
        "dataset": info.name,
        "architecture": args.architecture,
        "num_classes": info.num_classes,
        "initialization": initialization,
        "training_preprocessing": train_preprocess,
        "evaluation_preprocessing": eval_preprocess,
        "normalization_source": "initialization_checkpoint" if args.initialization == "imagenet" else "dataset_registry",
        "data_root": None if args.synthetic_data else str(args.data_root),
        "training_split": "train",
        "validation_split": "val",
        "training_seed": args.training_seed,
        "split_seed": args.split_seed,
        "device": str(args.device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "loss": "CrossEntropyLoss",
        "optimizer": {"name": "AdamW", "lr": args.learning_rate, "weight_decay": args.weight_decay},
        "scheduler": {"name": "CosineAnnealingWarmRestarts", **SCHEDULER_SETTINGS, "interval": "fractional_epoch"},
        "checkpoint_metric": "validation_macro_accuracy_present_classes",
        "smoke_test": args.smoke_test,
        "synthetic_data": args.synthetic_data,
        "batch_limit_per_split": batch_limit,
        "versions": {"torch": torch.__version__, "timm": timm.__version__},
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Saving training run to {run_dir}", flush=True)

    best_accuracy, best_epoch = -math.inf, 0
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, criterion, optimizer, scheduler, args.device, epoch, batch_limit)
        accuracy = validate(model, val_loader, args.device, info.num_classes, batch_limit)
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, epoch
            pending = run_dir / ".model.safetensors.tmp"
            save_file({key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}, pending)
            pending.replace(run_dir / "model.safetensors")

        pending = run_dir / ".last.pt.tmp"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "validation_macro_accuracy": accuracy,
            "best_epoch": best_epoch,
            "best_validation_macro_accuracy": best_accuracy,
        }, pending)
        pending.replace(run_dir / "last.pt")
        print(
            f"Epoch {epoch}/{args.epochs} | train loss {loss:.4f} | validation macro accuracy {accuracy:.4f} "
            f"| best epoch {best_epoch}",
            flush=True,
        )

    if args.smoke_test:
        del model, optimizer, scheduler
        verify_export(info, run_dir, args.device, preprocessing)


if __name__ == "__main__":
    main()

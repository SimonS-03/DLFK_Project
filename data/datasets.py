"""Dataset and DataLoader utilities for feature-reliance experiments.

Supports:
- Computer Vision (CV): imagenet, caltech101, flowers102, oxfordiiitpet, stl10
- Medical Imaging (MI, MedMNIST-v2 @ 224x224): bloodmnist, chestmnist, dermamnist,
  pathmnist, retinamnist
- Remote Sensing (RS, local ImageFolder): ucmerced, aid, patternnet, rsd46whu

Design note:
- `get_dataset(...)` returns a PyTorch `Dataset` with an optional `suppression_transform`
  hook applied *after* resizing/cropping and *before* `ToTensor()` / `Normalize()`.
- `get_dataloader(...)` wraps `get_dataset(...)` and returns a `torch.utils.data.DataLoader`.
- `get_dataset_info(name)` returns metadata (num_classes, task, default image size,
  normalization stats, and chance-level accuracy for RelativeAccuracy rescaling).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Callable, Optional, Sequence

from PIL import Image, ImageShow
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets as tv_datasets
from torchvision import transforms
import matplotlib.pyplot as plt

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class DatasetInfo:
    """Static metadata for a supported dataset."""

    name: str
    domain: str  # "cv", "mi", or "rs"
    num_classes: int
    task: str  # "multiclass" or "multilabel"
    image_size: int
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD

    @property
    def chance_accuracy(self) -> Optional[float]:
        """Chance-level accuracy (1 / C) for multiclass tasks; None for multilabel."""
        if self.task == "multiclass":
            return 1.0 / self.num_classes
        return None


DATASET_REGISTRY: dict[str, DatasetInfo] = {
    # Computer Vision
    "imagenet": DatasetInfo("imagenet", "cv", 1000, "multiclass", 224),
    "caltech101": DatasetInfo("caltech101", "cv", 101, "multiclass", 224),
    "flowers102": DatasetInfo("flowers102", "cv", 102, "multiclass", 224),
    "oxfordiiitpet": DatasetInfo("oxfordiiitpet", "cv", 37, "multiclass", 224),
    "stl10": DatasetInfo("stl10", "cv", 10, "multiclass", 224),
    # Medical Imaging (MedMNIST-v2 @ 224x224)
    "bloodmnist": DatasetInfo("bloodmnist", "mi", 8, "multiclass", 224),
    "chestmnist": DatasetInfo("chestmnist", "mi", 14, "multilabel", 224),
    "dermamnist": DatasetInfo("dermamnist", "mi", 7, "multiclass", 224),
    "pathmnist": DatasetInfo("pathmnist", "mi", 9, "multiclass", 224),
    "retinamnist": DatasetInfo("retinamnist", "mi", 5, "multiclass", 224),
    # Remote Sensing (local class-folder layout)
    "ucmerced": DatasetInfo("ucmerced", "rs", 21, "multiclass", 256),
    "aid": DatasetInfo("aid", "rs", 30, "multiclass", 600),
    "patternnet": DatasetInfo("patternnet", "rs", 38, "multiclass", 256),
    "rsd46whu": DatasetInfo("rsd46whu", "rs", 46, "multiclass", 256),
}


def get_dataset_info(name: str) -> DatasetInfo:
    """Return `DatasetInfo` for a registered dataset name (case-insensitive)."""
    key = name.lower()
    if key not in DATASET_REGISTRY:
        supported = ", ".join(sorted(DATASET_REGISTRY))
        raise ValueError(f"Unknown dataset '{name}'. Supported: {supported}")
    return DATASET_REGISTRY[key]


def _ensure_rgb(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def build_train_transform(
    image_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    normalize: bool = True,
) -> transforms.Compose:
    """Standard training transform from Appendix K.2 (RRC scale=(0.3, 1.0) + HF)."""
    ops: list[Callable] = [
        transforms.Lambda(_ensure_rgb),
        transforms.RandomResizedCrop(image_size, scale=(0.3, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
    ]
    if normalize:
        ops.append(transforms.Normalize(mean=mean, std=std))
    return transforms.Compose(ops)


def build_eval_transform(
    image_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    suppression_transform: Optional[Callable[[Image.Image], Image.Image]] = None,
    center_crop: bool = False,
    normalize: bool = True,
) -> transforms.Compose:
    """Evaluation transform with an optional feature-suppression hook.

    The `suppression_transform` is applied to the resized RGB `PIL.Image` *before*
    `ToTensor()` and `Normalize()`, so spatial/filtering/color operations work
    directly in image space.
    """
    ops: list[Callable] = [transforms.Lambda(_ensure_rgb)]
    if center_crop:
        resize_dim = int(round(image_size * 256 / 224))
        ops.extend([transforms.Resize(resize_dim), transforms.CenterCrop(image_size)])
    else:
        ops.append(transforms.Resize((image_size, image_size)))

    if suppression_transform is not None:
        ops.append(suppression_transform)

    ops.append(transforms.ToTensor())
    if normalize:
        ops.append(transforms.Normalize(mean=mean, std=std))
    return transforms.Compose(ops)


class _TransformedSubset(Dataset):
    """Wraps a base dataset + optional index list with its own transform.

    Avoids the common `torch.utils.data.Subset` pitfall where train and val
    splits accidentally share the same mutable `.transform` attribute.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        indices: Optional[Sequence[int]] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ) -> None:
        self.base_dataset = base_dataset
        self.indices = list(indices) if indices is not None else None
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self) -> int:
        return len(self.indices) if self.indices is not None else len(self.base_dataset)

    def __getitem__(self, idx: int):
        real_idx = self.indices[idx] if self.indices is not None else idx
        img, target = self.base_dataset[real_idx]
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target


def _stratified_split_indices(
    labels: Sequence[int],
    fractions: Sequence[float],
    seed: int = 42,
) -> list[list[int]]:
    """Deterministically split indices into stratified partitions by label."""
    if not abs(sum(fractions) - 1.0) < 1e-6:
        raise ValueError(f"Split fractions must sum to 1.0, got {fractions}")

    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        by_class[int(label)].append(idx)

    rng = random.Random(seed)
    splits: list[list[int]] = [[] for _ in fractions]

    for cls in sorted(by_class):
        cls_indices = by_class[cls]
        rng.shuffle(cls_indices)
        n = len(cls_indices)
        start = 0
        for i, frac in enumerate(fractions):
            if i == len(fractions) - 1:
                end = n
            else:
                end = start + int(round(frac * n))
            splits[i].extend(cls_indices[start:end])
            start = end

    for part in splits:
        rng.shuffle(part)
    return splits


def _stratified_subsample_indices(
    labels: Sequence[int],
    samples_per_class: int,
    seed: int = 42,
) -> list[int]:
    """Deterministically sample up to `samples_per_class` indices per class."""
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        by_class[int(label)].append(idx)

    rng = random.Random(seed)
    selected: list[int] = []
    for cls in sorted(by_class):
        cls_indices = by_class[cls]
        rng.shuffle(cls_indices)
        selected.extend(cls_indices[:samples_per_class])
    rng.shuffle(selected)
    return selected


def _load_cv_dataset(
    name: str,
    split: str,
    root: Path,
    transform: Callable,
    download: bool,
    val_fraction: float,
    seed: int,
    samples_per_class: Optional[int],
) -> Dataset:
    if name == "imagenet":
        if split not in {"val", "test", "train"}:
            raise ValueError(f"Invalid split '{split}' for ImageNet.")
        folder_split = "val" if split in {"val", "test"} else "train"
        split_dir = root / "imagenet" / folder_split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Expected ImageNet '{folder_split}' in ImageFolder layout at {split_dir}. "
                "Place class subfolders there (e.g., val/n01440764/*.JPEG) or use a "
                "downloaded/subsampled ImageNet validation directory."
            )
        base = tv_datasets.ImageFolder(root=str(split_dir))
        indices = (
            _stratified_subsample_indices(base.targets, samples_per_class, seed=seed)
            if samples_per_class is not None
            else None
        )
        return _TransformedSubset(base, indices=indices, transform=transform)

    if name == "flowers102":
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split '{split}' for Flowers102.")
        base = tv_datasets.Flowers102(root=str(root), split=split, download=download)
        indices = (
            _stratified_subsample_indices(base._labels, samples_per_class, seed=seed)
            if samples_per_class is not None
            else None
        )
        return _TransformedSubset(base, indices=indices, transform=transform)

    if name == "oxfordiiitpet":
        if split == "test":
            base = tv_datasets.OxfordIIITPet(root=str(root), split="test", download=download)
            indices = (
                _stratified_subsample_indices(base._labels, samples_per_class, seed=seed)
                if samples_per_class is not None
                else None
            )
            return _TransformedSubset(base, indices=indices, transform=transform)
        if split in {"train", "val"}:
            base = tv_datasets.OxfordIIITPet(root=str(root), split="trainval", download=download)
            train_idx, val_idx = _stratified_split_indices(
                base._labels, [1.0 - val_fraction, val_fraction], seed=seed
            )
            chosen = train_idx if split == "train" else val_idx
            return _TransformedSubset(base, indices=chosen, transform=transform)
        raise ValueError(f"Invalid split '{split}' for OxfordIIITPet.")

    if name == "stl10":
        if split == "test":
            base = tv_datasets.STL10(root=str(root), split="test", download=download)
            indices = (
                _stratified_subsample_indices(base.labels, samples_per_class, seed=seed)
                if samples_per_class is not None
                else None
            )
            return _TransformedSubset(base, indices=indices, transform=transform)
        if split in {"train", "val"}:
            base = tv_datasets.STL10(root=str(root), split="train", download=download)
            train_idx, val_idx = _stratified_split_indices(
                base.labels, [1.0 - val_fraction, val_fraction], seed=seed
            )
            chosen = train_idx if split == "train" else val_idx
            return _TransformedSubset(base, indices=chosen, transform=transform)
        raise ValueError(f"Invalid split '{split}' for STL10.")

    if name == "caltech101":
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split '{split}' for Caltech101.")
        base = tv_datasets.Caltech101(root=str(root), target_type="category", download=download)
        test_fraction = 0.2
        train_fraction = 1.0 - val_fraction - test_fraction
        train_idx, val_idx, test_idx = _stratified_split_indices(
            base.y, [train_fraction, val_fraction, test_fraction], seed=seed
        )
        split_map = {"train": train_idx, "val": val_idx, "test": test_idx}
        chosen = split_map[split]
        if samples_per_class is not None:
            sub_labels = [base.y[i] for i in chosen]
            rel_idx = _stratified_subsample_indices(sub_labels, samples_per_class, seed=seed)
            chosen = [chosen[i] for i in rel_idx]
        return _TransformedSubset(base, indices=chosen, transform=transform)

    raise ValueError(f"Unsupported CV dataset: {name}")


def _load_mi_dataset(
    name: str,
    split: str,
    root: Path,
    transform: Callable,
    download: bool,
    image_size: int,
    seed: int,
    samples_per_class: Optional[int],
) -> Dataset:
    try:
        import medmnist
    except ImportError as exc:
        raise ImportError(
            "The 'medmnist' package is required for medical imaging datasets. "
            "Install it with: pip install medmnist"
        ) from exc

    if split not in {"train", "val", "test"}:
        raise ValueError(f"Invalid split '{split}' for MedMNIST dataset '{name}'.")

    class_map = {
        "bloodmnist": medmnist.BloodMNIST,
        "chestmnist": medmnist.ChestMNIST,
        "dermamnist": medmnist.DermaMNIST,
        "pathmnist": medmnist.PathMNIST,
        "retinamnist": medmnist.RetinaMNIST,
    }
    mi_root = root / "medmnist"
    mi_root.mkdir(parents=True, exist_ok=True)
    base = class_map[name](
        split=split,
        root=str(mi_root),
        download=download,
        size=image_size,
        as_rgb=True,
    )

    info = get_dataset_info(name)
    if info.task == "multilabel":
        target_transform = lambda y: torch.as_tensor(y, dtype=torch.float32)
        indices = None
        if samples_per_class is not None:
            rng = random.Random(seed)
            all_idx = list(range(len(base)))
            rng.shuffle(all_idx)
            indices = all_idx[: samples_per_class * info.num_classes]
    else:
        target_transform = lambda y: int(y.item()) if hasattr(y, "item") else int(y)
        indices = (
            _stratified_subsample_indices(
                [int(y.item()) for y in base.labels], samples_per_class, seed=seed
            )
            if samples_per_class is not None
            else None
        )

    return _TransformedSubset(
        base,
        indices=indices,
        transform=transform,
        target_transform=target_transform,
    )


def _load_rs_dataset(
    name: str,
    split: str,
    root: Path,
    transform: Callable,
    val_fraction: float,
    seed: int,
    samples_per_class: Optional[int],
) -> Dataset:
    """Load a local Remote Sensing dataset organized in ImageFolder layout.

    Supports either:
    - Pre-split directories: `<root>/<name>/{train,val,test}/<class>/*`
    - Single directory: `<root>/<name>/<class>/*` (deterministically stratified 70/10/20)
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Invalid split '{split}' for RS dataset '{name}'.")

    ds_dir = root / name
    if not ds_dir.exists():
        raise FileNotFoundError(
            f"Remote sensing dataset '{name}' not found at {ds_dir}. "
            "Download it (e.g., from Kaggle or Hugging Face) into ImageFolder layout."
        )

    presplit_dir = ds_dir / split
    if presplit_dir.is_dir():
        base = tv_datasets.ImageFolder(root=str(presplit_dir))
        indices = (
            _stratified_subsample_indices(base.targets, samples_per_class, seed=seed)
            if samples_per_class is not None
            else None
        )
        return _TransformedSubset(base, indices=indices, transform=transform)

    base = tv_datasets.ImageFolder(root=str(ds_dir))
    test_fraction = 0.2
    train_fraction = 1.0 - val_fraction - test_fraction
    train_idx, val_idx, test_idx = _stratified_split_indices(
        base.targets, [train_fraction, val_fraction, test_fraction], seed=seed
    )
    chosen = {"train": train_idx, "val": val_idx, "test": test_idx}[split]
    if samples_per_class is not None:
        sub_labels = [base.targets[i] for i in chosen]
        rel_idx = _stratified_subsample_indices(sub_labels, samples_per_class, seed=seed)
        chosen = [chosen[i] for i in rel_idx]
    return _TransformedSubset(base, indices=chosen, transform=transform)


def get_dataset(
    name: str,
    split: str = "test",
    root: str | Path = "./data/raw",
    suppression_transform: Optional[Callable[[Image.Image], Image.Image]] = None,
    image_size: Optional[int] = None,
    mean: Optional[Sequence[float]] = None,
    std: Optional[Sequence[float]] = None,
    normalize: bool = True,
    center_crop: Optional[bool] = None,
    download: bool = True,
    val_fraction: float = 0.1,
    seed: int = 42,
    samples_per_class: Optional[int] = None,
) -> Dataset:
    """Return a PyTorch `Dataset` for any supported CV, MI, or RS benchmark.

    Args:
        name: Dataset identifier (see `DATASET_REGISTRY`).
        split: One of `"train"`, `"val"`, `"test"`.
        root: Base directory for downloaded/local datasets.
        suppression_transform: Optional callable `(PIL.Image) -> PIL.Image` applied
            during evaluation (`split != "train"`) after resizing and before
            tensor conversion / normalization.
        image_size: Target spatial size; defaults to the paper's resolution in
            `DATASET_REGISTRY` (224 for CV/MI, 256/600 for RS).
        mean: Channel normalization mean; defaults to ImageNet stats.
        std: Channel normalization std; defaults to ImageNet stats.
        normalize: Set `False` to return `[0, 1]` tensors (useful for suppression
            validation metrics like LV, HFE, ESSIM, GC or plotting).
        center_crop: Whether eval uses `Resize(256) + CenterCrop(224)` instead of
            direct `Resize((H, W))`. Defaults to `True` for ImageNet, `False` otherwise.
        download: Auto-download datasets when supported (`torchvision`, `medmnist`).
        val_fraction: Fraction of training data held out for `val` when a dataset
            has no official validation split.
        seed: Random seed for deterministic splits and stratified subsampling.
        samples_per_class: Optional cap per class (e.g., `10` on ImageNet val gives
            a deterministic 10,000-image stratified subset).
    """
    info = get_dataset_info(name)
    root_path = Path(root)
    size = image_size if image_size is not None else info.image_size
    norm_mean = tuple(mean) if mean is not None else info.mean
    norm_std = tuple(std) if std is not None else info.std

    if split == "train":
        if suppression_transform is not None:
            raise ValueError("`suppression_transform` is intended for val/test evaluation only.")
        transform = build_train_transform(
            image_size=size, mean=norm_mean, std=norm_std, normalize=normalize
        )
    else:
        use_center_crop = (info.name == "imagenet") if center_crop is None else center_crop
        transform = build_eval_transform(
            image_size=size,
            mean=norm_mean,
            std=norm_std,
            suppression_transform=suppression_transform,
            center_crop=use_center_crop,
            normalize=normalize,
        )

    if info.domain == "cv":
        return _load_cv_dataset(
            info.name, split, root_path, transform, download, val_fraction, seed, samples_per_class
        )
    if info.domain == "mi":
        return _load_mi_dataset(
            info.name, split, root_path, transform, download, size, seed, samples_per_class
        )
    if info.domain == "rs":
        return _load_rs_dataset(
            info.name, split, root_path, transform, val_fraction, seed, samples_per_class
        )
    raise ValueError(f"Unhandled domain '{info.domain}' for dataset '{name}'.")


def get_dataloader(
    name: str,
    split: str = "test",
    batch_size: int = 64,
    num_workers: int = 4,
    shuffle: Optional[bool] = None,
    pin_memory: Optional[bool] = None,
    drop_last: bool = False,
    **dataset_kwargs,
) -> DataLoader:
    """Return a PyTorch `DataLoader` wrapping `get_dataset(...)`.

    All extra keyword arguments (e.g., `root`, `suppression_transform`,
    `samples_per_class`, `normalize`, `seed`) are forwarded to `get_dataset`.
    """
    dataset = get_dataset(name=name, split=split, **dataset_kwargs)
    do_shuffle = (split == "train") if shuffle is None else shuffle
    use_pin_memory = torch.cuda.is_available() if pin_memory is None else pin_memory
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=do_shuffle,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        drop_last=drop_last,
    )


def compute_channel_stats(
    dataset: Dataset,
    batch_size: int = 64,
    num_workers: int = 4,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute per-channel (mean, std) over a dataset loaded with `normalize=False`.

    Useful for MI and RS datasets when matching Appendix K.2's dataset-specific
    normalization statistics.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sq_sum = torch.zeros(3, dtype=torch.float64)
    total_pixels = 0

    for images, _ in loader:
        imgs = images.to(dtype=torch.float64)
        b, _, h, w = imgs.shape
        total_pixels += b * h * w
        channel_sum += imgs.sum(dim=(0, 2, 3))
        channel_sq_sum += (imgs ** 2).sum(dim=(0, 2, 3))

    mean = channel_sum / total_pixels
    std = torch.sqrt(channel_sq_sum / total_pixels - mean ** 2)
    return tuple(mean.tolist()), tuple(std.tolist())

if __name__ == "__main__":
    
    flowers = get_dataset("flowers102", split="val", normalize=False)
    img, label = flowers[0]
    plt.imshow(img.permute(1, 2, 0))
    plt.show()
    
    

"""Load published or locally trained classifiers and their input metadata."""

from __future__ import annotations

import json
from pathlib import Path

import timm
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from safetensors.torch import load_file
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

__all__ = ["MEDMNIST_CHECKPOINT_DATASETS", "load_model"]

_DEFAULT_MODELS_DIR = Path(__file__).resolve().parent / "pretrained_models"
_MEDMNIST_CLASSES = {
    "bloodmnist": 8,
    "pathmnist": 9,
    "dermamnist": 7,
    "retinamnist": 5,
}
MEDMNIST_CHECKPOINT_DATASETS = tuple(_MEDMNIST_CLASSES)
_CHECKPOINT_FILES = ("config.json", "model.safetensors")


def _checkpoint_dir(repo_id: str, models_dir: Path, allow_download: bool) -> Path:
    """Find a complete cached snapshot or download its config and weights."""
    expected = models_dir / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    allow_patterns = list(_CHECKPOINT_FILES)
    try:
        # Keep the Hub snapshot path intact so its final component is the revision.
        directory = Path(
            snapshot_download(
                repo_id,
                cache_dir=models_dir,
                local_files_only=True,
                allow_patterns=allow_patterns,
            )
        )
    except LocalEntryNotFoundError:
        directory = None

    if directory is not None and all((directory / name).is_file() for name in _CHECKPOINT_FILES):
        return directory

    if allow_download:
        # If a snapshot is incomplete, finish downloading the same revision.
        revision = directory.name if directory is not None else "main"
        directory = Path(
            snapshot_download(
                repo_id,
                cache_dir=models_dir,
                revision=revision,
                allow_patterns=allow_patterns,
            )
        )
        if all((directory / name).is_file() for name in _CHECKPOINT_FILES):
            return directory

    location = directory if directory is not None else expected / "<revision>"
    missing = ", ".join(name for name in _CHECKPOINT_FILES if not (location / name).is_file())
    raise FileNotFoundError(f"Checkpoint {repo_id} is missing {missing} under {location}.")


def _dataloader_kwargs(config: dict, *, imagenet: bool) -> dict:
    """Extract the input settings supported by data.datasets.get_dataloader."""
    preprocess = config | config.get("pretrained_cfg", {}) | config.get("preprocessing", {})
    input_size = preprocess.get("input_size")
    image_size = preprocess.get("image_size", 224)
    if isinstance(input_size, int):
        image_size = input_size
    elif input_size is not None:
        channels, height, width = input_size
        if channels != 3 or height != width:
            raise ValueError(f"Expected a square RGB input, got {input_size!r}.")
        image_size = height

    normalization = preprocess | preprocess.get("normalization", {})
    return {
        "image_size": image_size,
        "mean": tuple(normalization.get("mean", IMAGENET_DEFAULT_MEAN)),
        "std": tuple(normalization.get("std", IMAGENET_DEFAULT_STD)),
        "center_crop": imagenet,
        "normalize": True,
    }


def _load_trained_model(
    dataset: str, directory: Path, device: str | torch.device,
) -> tuple[torch.nn.Module, dict, dict]:
    from data.datasets import get_dataset_info

    info = get_dataset_info(dataset)
    config_path = directory / "config.json"
    weights_path = directory / "model.safetensors"
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    if config["dataset"] != dataset:
        raise ValueError(f"Checkpoint at {directory} is for {config['dataset']}; requested {dataset}.")
    if info.task != "multiclass" or config["num_classes"] != info.num_classes:
        raise ValueError(f"Checkpoint at {directory} does not match the single-label registry entry for {dataset}.")

    preprocess = config["evaluation_preprocessing"]
    dataloader_kwargs = {
        "image_size": preprocess["image_size"],
        "mean": tuple(preprocess["mean"]),
        "std": tuple(preprocess["std"]),
        "center_crop": preprocess["center_crop"],
        "normalize": preprocess["normalize"],
    }
    model = timm.create_model(config["architecture"], pretrained=False, num_classes=info.num_classes)
    model.load_state_dict(load_file(weights_path), strict=True)
    metadata = {
        "architecture": config["architecture"],
        "num_classes": info.num_classes,
        "config_path": str(config_path),
        "weights_path": str(weights_path),
        "initialization": config["initialization"],
        "training_augmentation": config["training_preprocessing"],
    }
    return model.to(device).eval(), metadata, dataloader_kwargs


def load_model(
    dataset_name: str,
    *,
    models_dir: str | Path = _DEFAULT_MODELS_DIR,
    allow_download: bool = False,
    device: str | torch.device = "cpu",
    checkpoint_dir: str | Path | None = None,
) -> tuple[torch.nn.Module, dict, dict]:
    """Load the selected dataset's classifier in evaluation mode.

    Args:
        dataset_name: A registered single-label dataset for local runs.
            Published defaults cover ImageNet and the four MedMNIST classifiers.
        models_dir: Hugging Face cache directory, defaulting to
            `models/pretrained_models/`. Each repository stores files
            under `models--<owner>--<repo>/snapshots/<commit>/` and selects
            the commit through `models--<owner>--<repo>/refs/main`.
        allow_download: Fetch missing files from the Hub when true.
        device: PyTorch device for the returned model.
        checkpoint_dir: Local training run containing config.json and the best
            validation weights in model.safetensors. Defaults to the published checkpoint.

    Returns:
        A tuple of the model, checkpoint metadata (including the Hub commit for published checkpoints),
        and keyword arguments to unpack into `get_dataloader(dataset_name, **kwargs)`.

    Raises:
        ValueError: The dataset is unsupported or the checkpoint config is invalid.
        FileNotFoundError: A required checkpoint file is unavailable.
        RuntimeError: The checkpoint weights do not match the model.
    """
    dataset = dataset_name.lower()
    if checkpoint_dir is not None:
        return _load_trained_model(dataset, Path(checkpoint_dir).expanduser().resolve(), device)

    imagenet = dataset == "imagenet"
    if imagenet:
        architecture = "resnet50.tv_in1k"
        repo_id = f"timm/{architecture}"
        num_classes = 1000
    elif dataset in _MEDMNIST_CLASSES:
        architecture = "densenet121"
        repo_id = f"sdoerrich97/colorist_densenet121_{dataset}_s133560673"
        num_classes = _MEDMNIST_CLASSES[dataset]
    else:
        supported = ", ".join(("imagenet", *_MEDMNIST_CLASSES))
        raise ValueError(f"Unsupported dataset {dataset_name!r}. Expected one of: {supported}.")

    directory = _checkpoint_dir(repo_id, Path(models_dir).expanduser().resolve(), allow_download)
    config_path = directory / "config.json"
    weights_path = directory / "model.safetensors"
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    dataloader_kwargs = _dataloader_kwargs(config, imagenet=imagenet)

    model = timm.create_model(architecture, pretrained=False, num_classes=num_classes)
    model.load_state_dict(load_file(weights_path), strict=True)
    metadata = {
        "repo_id": repo_id,
        "revision": directory.name,
        "architecture": architecture,
        "num_classes": num_classes,
        "config_path": str(config_path),
        "weights_path": str(weights_path),
        "training_augmentation": None if imagenet else {
            "name": "Colorist",
            "color_space": "RGB",
            "probability": 0.3,
        },
    }
    return model.to(device).eval(), metadata, dataloader_kwargs

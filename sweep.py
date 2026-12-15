"""Evaluate suppression sweeps on local ImageNet and MedMNIST splits."""

import argparse
import hashlib
import json
import random
from copy import copy
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from data.datasets import build_eval_transform, get_dataset
from evaluation import evaluate
from models.load_pretrained_models import MEDMNIST_CHECKPOINT_DATASETS, load_model
from suppressions.suppression_transforms import (
    BilateralFilter,
    Grayscale,
    PatchShuffle_Like_Paper,
    SinusoidalWarp,
)


PROJECT_ROOT = Path(__file__).resolve().parent
CONDITIONS = (
    ("shape", PatchShuffle_Like_Paper, "grid_size", [
        {"grid_size": size} for size in (2, 4, 6, 8, 10, 12)
    ]),
    ("shape_warp", SinusoidalWarp, "amplitude", [
        {"amplitude": amp, "period": 112.0} for amp in (10, 20, 30, 40, 50, 60)
    ]),
    ("texture", BilateralFilter, "diameter", [
        {"diameter": diameter, "sigma_color": sigma_color, "sigma_space": 75}
        for diameter, sigma_color in zip((4, 6, 8, 10, 12, 14), (50, 80, 110, 140, 170, 200))
    ]),
    ("color", Grayscale, "alpha", [
        {"alpha": alpha} for alpha in (0.2, 0.4, 0.6, 0.8, 1.0)
    ]),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", default="imagenet",
        choices=("imagenet", *MEDMNIST_CHECKPOINT_DATASETS, "medmnist", "all"),
        help="Choose one dataset, all MedMNIST datasets with local checkpoints, or both groups",
    )
    parser.add_argument(
        "--split", choices=("val", "test", "both"), default="val",
        help="Evaluation split (default: val). With both, ImageNet contributes validation only.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--num-images", type=int, default=50,
        help="Number of images to sample per split (default: 50)",
    )
    selection.add_argument(
        "--full-split", "--full-validation", action="store_true",
        help="Use every image in each selected local split in dataset order",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="mps", help="PyTorch device, such as cpu, mps, or cuda")
    parser.add_argument(
        "--data-root", type=Path, default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing imagenet/val and/or medmnist",
    )
    parser.add_argument(
        "--results-root", type=Path, default=PROJECT_ROOT / "results",
        help="Directory under which <dataset>/<sweep_id> is created",
    )
    parser.add_argument("--subset-seed", type=int, default=42, help="Seed for image selection")
    parser.add_argument("--suppression-seed", type=int, default=42, help="Seed for patch shuffle")
    parser.add_argument(
        "--square-resize", action="store_true",
        help="Resize directly to the checkpoint input dimensions",
    )
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="Run the baseline and the first setting from each family",
    )
    args = parser.parse_args()
    if args.num_images < 1:
        parser.error("--num-images must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.split == "test" and args.dataset in ("imagenet", "all"):
        parser.error("ImageNet uses validation. Select --dataset medmnist for test-only sweeps.")
    return args


def sample_manifest(dataset, indices, data_root: Path) -> list[dict]:
    base = dataset.base_dataset
    samples = getattr(base, "samples", None)
    manifest = []
    for index in indices:
        base_index = index if dataset.indices is None else dataset.indices[index]
        if samples is None:
            manifest.append({"index": index, "label": int(base.labels[base_index].item())})
        else:
            path, label = samples[base_index]
            manifest.append({
                "index": index,
                "path": Path(path).relative_to(data_root).as_posix(),
                "label": label,
            })
    return manifest


def preprocessing_metadata(transform: transforms.Compose) -> dict:
    resize = next(op for op in transform.transforms if isinstance(op, transforms.Resize))
    crop = next((op for op in transform.transforms if isinstance(op, transforms.CenterCrop)), None)
    normalize = next(op for op in transform.transforms if isinstance(op, transforms.Normalize))
    return {
        "color_mode": "RGB",
        "resize": {
            "size": resize.size,
            "mode": "shorter_edge" if isinstance(resize.size, int) else "square",
            "interpolation": resize.interpolation.value,
            "antialias": resize.antialias,
        },
        "center_crop": crop.size if crop else None,
        "mean": list(normalize.mean),
        "std": list(normalize.std),
    }


def main() -> None:
    args = parse_args()
    data_root = args.data_root.expanduser().resolve()
    if args.dataset == "all":
        datasets = ("imagenet", *MEDMNIST_CHECKPOINT_DATASETS)
    elif args.dataset == "medmnist":
        datasets = MEDMNIST_CHECKPOINT_DATASETS
    else:
        datasets = (args.dataset,)

    for dataset_name in datasets:
        model, checkpoint, dataset_kwargs = load_model(
            dataset_name, device=args.device, allow_download=False
        )
        if args.square_resize:
            dataset_kwargs["center_crop"] = False
        splits = ("val", "test") if args.split == "both" else (args.split,)
        if dataset_name == "imagenet":
            splits = ("val",)
        for split in splits:
            run_sweep(args, dataset_name, split, data_root, model, checkpoint, dataset_kwargs)


def run_sweep(args, dataset_name, split, data_root, model, checkpoint, dataset_kwargs) -> None:
    started_at = datetime.now(timezone.utc)
    clean_dataset = get_dataset(
        dataset_name, split=split, root=data_root, download=False, **dataset_kwargs
    )
    if args.full_split:
        indices = list(range(len(clean_dataset)))
    else:
        if args.num_images > len(clean_dataset):
            raise SystemExit(f"--num-images exceeds the {len(clean_dataset)} images in {dataset_name}/{split}")
        indices = random.Random(args.subset_seed).sample(range(len(clean_dataset)), args.num_images)

    manifest = sample_manifest(clean_dataset, indices, data_root)
    # ImageNet manifests already include the dataset and split in their paths.
    subset_identity = manifest if dataset_name == "imagenet" else [dataset_name, split, manifest]
    subset_id = hashlib.sha256(
        json.dumps(subset_identity, separators=(",", ":")).encode()
    ).hexdigest()
    preprocessing = preprocessing_metadata(clean_dataset.transform)
    sweep_id = f"{started_at:%Y%m%dT%H%M%SZ}-{uuid4().hex}"
    run_dir = args.results_root.expanduser() / dataset_name / sweep_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "subset.json").write_text(json.dumps({
        "subset_id": subset_id,
        "dataset": dataset_name,
        "split": split,
        "data_root": str(data_root),
        "selection": f"full_{'validation' if split == 'val' else 'test'}" if args.full_split else "random_subset",
        "subset_seed": args.subset_seed,
        "samples": manifest,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saving {dataset_name}/{split} sweep to {run_dir.resolve()}", flush=True)

    common = {
        "sweep_id": sweep_id,
        "sweep_started_at_utc": started_at.isoformat(),
        "dataset": dataset_name,
        "split": split,
        "subset_id": subset_id,
        "checkpoint_id": f"{checkpoint['repo_id']}@{checkpoint['revision']}",
        "device": args.device,
        "batch_size": args.batch_size,
        "preprocessing": preprocessing,
        "subset_seed": args.subset_seed,
        "suppression_seed": args.suppression_seed,
    }
    results_path = run_dir / "results.jsonl"

    def run_condition(dataset, family, name, params, x_axis, baseline_run_id):
        run_id = uuid4().hex
        condition_started_at = datetime.now(timezone.utc)
        loader = DataLoader(
            Subset(dataset, indices), batch_size=args.batch_size, shuffle=False, num_workers=0
        )
        # PatchShuffle_Like_Paper uses Python's global random module.
        random.seed(args.suppression_seed)
        metrics = evaluate(model, loader, args.device)
        if metrics["n_examples"] != len(indices):
            raise RuntimeError(f"{name} {params} evaluated an unexpected number of images")
        record = {
            **common,
            "run_id": run_id,
            "started_at_utc": condition_started_at.isoformat(),
            "baseline_run_id": baseline_run_id,
            "suppression": name,
            "suppression_params": params,
            "curve_family": family,
            "x_axis": x_axis,
            "x_value": 0 if x_axis is None else params[x_axis],
            **metrics,
        }
        with results_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, allow_nan=False) + "\n")
        print(f"{name} {params} | top-1 {metrics['top1_accuracy']:.4f}", flush=True)
        return run_id

    baseline_run_id = run_condition(clean_dataset, None, "none", {}, None, None)
    for family, transform_class, x_axis, settings in CONDITIONS:
        selected_settings = settings[:1] if args.smoke_test else settings
        for params in selected_settings:
            # Share the loaded images, labels, and index mapping across conditions.
            dataset = copy(clean_dataset)
            dataset.transform = build_eval_transform(
                suppression_transform=transform_class(**params), **dataset_kwargs
            )
            if (
                len(dataset) != len(clean_dataset)
                or sample_manifest(dataset, indices, data_root) != manifest
            ):
                raise RuntimeError(f"{family} {params} changed the selected images or labels")
            run_condition(dataset, family, transform_class.__name__, params, x_axis, baseline_run_id)


if __name__ == "__main__":
    main()

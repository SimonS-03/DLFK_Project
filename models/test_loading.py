"""Load published and locally trained classifiers and report validation accuracy."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from data.datasets import DATASET_REGISTRY, get_dataloader
from evaluation import evaluate
from models.load_pretrained_models import MEDMNIST_CHECKPOINT_DATASETS, load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str.lower, choices=sorted(DATASET_REGISTRY))
    parser.add_argument("--source", choices=("all", "published", "trained"), default="all")
    parser.add_argument("--device", default="cpu", help="PyTorch device, such as cpu, mps, or cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--trained-dir", type=Path, default=PROJECT_ROOT / "models" / "trained_models")
    parser.add_argument("--download-data", action="store_true", help="Allow dataset downloads when supported")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    return args

 
def check_model(args, dataset, checkpoint_dir, config) -> bool:
    label = checkpoint_dir.name if checkpoint_dir is not None else f"{dataset} (published)"
    try:
        model, _, preprocessing = load_model(
            dataset, checkpoint_dir=checkpoint_dir, device=args.device,
            allow_download=checkpoint_dir is None,
        )
    except Exception as error:
        print(f"{label}: failed to load ({error})", flush=True)
        return False

    split = config.get("validation_split", "val")
    print(f"{label}: loaded successfully, evaluating {split} on {args.device}", flush=True)
    try:
        dataloader = get_dataloader(
            dataset, split=split, root=args.data_root.expanduser(), download=args.download_data,
            seed=config.get("split_seed", 42), batch_size=args.batch_size, num_workers=0,
            **preprocessing,
        )
        metrics = evaluate(model, dataloader, args.device)
    except Exception as error:
        print(f"{label}: validation failed ({error})", flush=True)
        return False

    print(
        f"{label}: validation top-1 accuracy {metrics['top1_accuracy']:.2%} "
        f"({metrics['n_correct']}/{metrics['n_examples']})",
        flush=True,
    )
    return True


def main() -> int:
    args = parse_args()
    checkpoints = []
    exit_code = 0

    if args.source in ("all", "published"):
        for dataset in ("imagenet", *MEDMNIST_CHECKPOINT_DATASETS):
            if args.dataset in (None, dataset):
                checkpoints.append((dataset, None, {}))
    if args.source in ("all", "trained"):
        for config_path in sorted(args.trained_dir.expanduser().glob("*/config.json")):
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
                dataset = config["dataset"]
            except (OSError, ValueError, TypeError, KeyError) as error:
                print(f"{config_path.parent.name}: invalid run config ({error})", flush=True)
                exit_code = 1
                continue
            if args.dataset in (None, dataset):
                checkpoints.append((dataset, config_path.parent, config))

    if not checkpoints:
        print("No matching checkpoints found.", flush=True)
        return 1
    for dataset, checkpoint_dir, config in checkpoints:
        if not check_model(args, dataset, checkpoint_dir, config):
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

"""Evaluate one clean or suppressed condition on a small ImageNet sample."""

import argparse
import json
import random
from pathlib import Path

from torch.utils.data import DataLoader, Subset

from data.datasets import get_dataset
from evaluation import evaluate
from models.load_pretrained_models import load_model
from suppressions.suppression_transforms import (
    BilateralFilter,
    ChannelShuffle,
    GaussianBlur,
    Grayscale,
    PatchRotation,
    PatchShuffle,
    PatchShuffle_Like_Paper,
    SinusoidalWarp,
)


SUPPRESSIONS = {
    "patch-shuffle": PatchShuffle,
    "patch-shuffle-like-paper": PatchShuffle_Like_Paper,
    "patch-rotation": PatchRotation,
    "sinusoidal-warp": SinusoidalWarp,
    "bilateral-filter": BilateralFilter,
    "gaussian-blur": GaussianBlur,
    "grayscale": Grayscale,
    "channel-shuffle": ChannelShuffle,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-images", type=int, default=50, help="Number of images to sample")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="mps", help="PyTorch device, such as cpu, mps, or cuda")
    parser.add_argument(
        "--suppression",
        choices=("none", *SUPPRESSIONS),
        default="none",
        help="Suppression to apply with its default settings (default: none)",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "raw",
        help="Directory containing imagenet/val",
    )
    args = parser.parse_args()
    if args.num_images < 1:
        parser.error("--num-images must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    suppression_factory = SUPPRESSIONS.get(args.suppression)
    suppression_transform = suppression_factory() if suppression_factory is not None else None
    model, _, dataset_kwargs = load_model("imagenet", device=args.device)
    dataset = get_dataset(
        "imagenet",
        split="val",
        root=args.data_root,
        download=False,
        suppression_transform=suppression_transform,
        **dataset_kwargs,
    )
    if args.num_images > len(dataset):
        parser.error(f"--num-images exceeds the {len(dataset)} available validation images")

    indices = random.Random(42).sample(range(len(dataset)), args.num_images) # seeded random order on the images
    dataloader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size)
    random.seed(42)  # Make randomized suppressions reproducible across runs.
    print(json.dumps(evaluate(model, dataloader, args.device), indent=2))


if __name__ == "__main__":
    main()

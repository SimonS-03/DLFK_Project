"""Model evaluation for one feature-suppression experiment condition."""

from time import perf_counter

import torch
from torch.utils.data import DataLoader


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: str | torch.device,
) -> dict[str, int | float]:
    """Evaluate a single-label classifier on a configured dataloader.

    The model is already on `device` and returns logits shaped (B, num_classes).
    The loader yields (images, targets) pairs with one class index per image.
    """
    device = torch.device(device)
    model.eval()
    n_examples = 0
    n_correct = 0

    with torch.inference_mode():
        _synchronize(device)
        start = perf_counter()
        for images, targets in dataloader:
            images = images.to(device)
            targets = targets.to(device)
            if targets.ndim == 2 and targets.shape[1] == 1:
                targets = targets.squeeze(1)

            batch_size = images.shape[0]
            if targets.shape != (batch_size,):
                raise ValueError(
                    "Expected one class label per image with targets of shape "
                    f"(B,) or (B, 1), got {tuple(targets.shape)} for B={batch_size}."
                )
            if batch_size == 0:
                continue

            logits = model(images)
            predictions = logits.argmax(dim=1)
            n_correct += (predictions == targets).sum().item()
            n_examples += batch_size

        _synchronize(device)
        elapsed_seconds = perf_counter() - start

    if n_examples == 0:
        raise ValueError("Cannot evaluate top-1 accuracy: the dataloader yielded no examples.")

    return {
        "n_examples": n_examples,
        "n_correct": n_correct,
        "top1_accuracy": n_correct / n_examples,
        "elapsed_seconds": elapsed_seconds,
    }

"""Smoke-test all supported pretrained models."""

if __package__:
    from .load_pretrained_models import load_model
else:
    from load_pretrained_models import load_model


def main() -> int:
    datasets = ("imagenet", "bloodmnist", "pathmnist", "dermamnist", "retinamnist")
    exit_code = 0

    for dataset in datasets:
        try:
            model, metadata, kwar = load_model(dataset, allow_download=True)
        except Exception as error:
            print(f"{dataset}: failed to load ({error})")
            exit_code = 1
        else:
            print(f"{dataset}: loaded successfully")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

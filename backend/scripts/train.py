"""Train the SVM variants, save the combined pipeline artifact and metrics."""

import argparse
from pathlib import Path

from pattern_recognition.core.config import artifact_path, dataset_dir, results_path
from pattern_recognition.recognition.training import (
    DEFAULT_MAX_PER_CLASS,
    train_and_evaluate,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--artifact", type=Path, default=None)
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=DEFAULT_MAX_PER_CLASS,
        help="images per class used for training; 0 = all (default: %(default)s)",
    )
    args = parser.parse_args()

    results = train_and_evaluate(
        args.dataset or dataset_dir(),
        args.artifact or artifact_path(),
        args.results or results_path(),
        max_per_class=args.max_per_class,
    )

    dataset = results["dataset"]
    print(
        f"dataset: {dataset['path']} "
        f"({dataset['samples']} of {dataset['available_samples']} images, "
        f"max {dataset['max_per_class']}/class)"
    )
    for name, metrics in results["variants"].items():
        print(
            f"{name}: accuracy={metrics['accuracy']:.3f} "
            f"precision={metrics['precision']:.3f} "
            f"recall={metrics['recall']:.3f} f1={metrics['f1']:.3f} "
            f"confusion={metrics['confusion_matrix']}"
        )
    print(f"artifact: {args.artifact or artifact_path()}")
    print(f"results: {args.results or results_path()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

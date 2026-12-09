"""Extract the shared GLCM/LBP texture features for every dataset image and write a CSV."""

import argparse
import csv
from pathlib import Path

from pattern_recognition.core.config import (
    dataset_dir,
    dataset_samples,
    features_path,
)
from pattern_recognition.recognition.feature_extraction import (
    FEATURE_NAMES,
    extract_features,
)
from pattern_recognition.recognition.preprocessing import preprocess_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    root = args.dataset or dataset_dir()
    output = args.output or features_path()
    samples = dataset_samples(root)
    if not samples:
        print(f"No images found in {root}")
        return 1

    rows = []
    for path, label, sublabel in samples:
        rows.append(
            [label, sublabel, *extract_features(preprocess_file(path)).tolist()]
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "sublabel", *FEATURE_NAMES])
        writer.writerows(rows)

    print(f"wrote {len(rows)} rows x {len(FEATURE_NAMES) + 2} columns to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

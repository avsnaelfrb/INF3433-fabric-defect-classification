"""Report image counts, dimensions, and readability for the class directories."""

import argparse
from collections import Counter
from pathlib import Path

import cv2

from pattern_recognition.core.config import dataset_dir, dataset_samples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None)
    args = parser.parse_args()

    root = args.dataset or dataset_dir()
    samples = dataset_samples(root)
    print(f"Dataset: {root}")
    if not samples:
        print(
            "No images found. Expected "
            f"{root}/normal/*.jpg|png and {root}/defective/<defect>/*.jpg|png"
        )
        return 1

    present = {label for _, label, _ in samples}
    classes = (["normal"] if "normal" in present else []) + sorted(
        present - {"normal"}
    )
    for label in classes:
        label_samples = [
            (path, sublabel)
            for path, sample_label, sublabel in samples
            if sample_label == label
        ]
        sublabels = Counter(sublabel for _, sublabel in label_samples)
        dimensions = Counter()
        for path, _ in label_samples:
            image = cv2.imread(str(path))
            dimensions[
                "unreadable" if image is None
                else f"{image.shape[1]}x{image.shape[0]}"
            ] += 1
        print(f"{label}: {len(label_samples)} images")
        for sublabel, count in sublabels.most_common():
            print(f"  sublabel {sublabel}: {count}")
        for size, count in dimensions.most_common():
            print(f"  {size}: {count}")

    print(f"total: {len(samples)} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

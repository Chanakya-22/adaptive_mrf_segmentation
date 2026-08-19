"""Evaluate saved CNN, fixed-MRF, and adaptive-MRF segmentation masks."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import get_oxford_pet_dataset
from src.metrics import binary_iou, boundary_f_score


SAMPLE_PATTERN = re.compile(r"sample_(\d+)_")


def _sample_indices(directory: Path, suffix: str) -> set[int]:
    """Return numeric sample IDs for one output directory and filename suffix."""

    indices: set[int] = set()
    for path in directory.glob(f"sample_*{suffix}"):
        match = SAMPLE_PATTERN.match(path.name)
        if match:
            indices.add(int(match.group(1)))
    return indices


def _load_mask(path: Path) -> np.ndarray:
    """Load a saved grayscale segmentation mask or raise a clear error."""

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise OSError(f"Could not read prediction mask: {path}")
    return mask


def _mean_metrics(
    predictions: list[np.ndarray],
    ground_truths: list[np.ndarray],
    tolerance: int,
) -> tuple[float, float]:
    """Return mean IoU and mean boundary F1 for one prediction set."""

    ious = []
    boundary_scores = []
    for prediction, ground_truth in zip(predictions, ground_truths):
        ious.append(binary_iou(prediction, ground_truth))
        boundary_scores.append(boundary_f_score(prediction, ground_truth, tolerance)[2])
    return float(np.mean(ious)), float(np.mean(boundary_scores))


def main() -> None:
    """Evaluate the common saved sample IDs against Oxford Pet test masks."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-images", type=int, default=None)
    parser.add_argument("--tolerance", type=int, default=2)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs")
    args = parser.parse_args()
    if args.num_images is not None and args.num_images < 1:
        parser.error("--num-images must be at least 1")
    if args.tolerance < 0:
        parser.error("--tolerance must be non-negative")

    cnn_dir = args.output_root / "cnn"
    fixed_dir = args.output_root / "fixed_mrf"
    adaptive_dir = args.output_root / "adaptive_mrf"
    common_indices = (
        _sample_indices(cnn_dir, "_cnn_mask.png")
        & _sample_indices(fixed_dir, "_fixed_mrf_mask.png")
        & _sample_indices(adaptive_dir, "_adaptive_mrf_mask.png")
    )
    indices = sorted(common_indices)
    if args.num_images is not None:
        indices = indices[: args.num_images]
    if not indices:
        raise FileNotFoundError("No common CNN, fixed-MRF, and adaptive-MRF masks were found")

    dataset = get_oxford_pet_dataset(root=args.data_root, split="test", download=True)
    metrics_by_method: dict[str, tuple[float, float]] = {}
    for method, directory, suffix in (
        ("CNN", cnn_dir, "_cnn_mask.png"),
        ("Fixed MRF", fixed_dir, "_fixed_mrf_mask.png"),
        ("Adaptive MRF", adaptive_dir, "_adaptive_mrf_mask.png"),
    ):
        predictions = []
        ground_truths = []
        for index in indices:
            prediction = _load_mask(directory / f"sample_{index:04d}{suffix}")
            _, ground_truth = dataset[index]
            if prediction.shape != ground_truth.shape:
                raise ValueError(
                    f"{method} sample {index} shape {prediction.shape} does not match "
                    f"ground truth shape {ground_truth.shape}"
                )
            predictions.append(prediction)
            ground_truths.append(ground_truth)
        metrics_by_method[method] = _mean_metrics(predictions, ground_truths, args.tolerance)

    print(f"Evaluated {len(indices)} image(s) with boundary tolerance {args.tolerance}")
    print(f"{'Method':<20}{'Mean IoU':>12}{'Mean Boundary F-score':>25}")
    for method in ("CNN", "Fixed MRF", "Adaptive MRF"):
        iou, boundary_f1 = metrics_by_method[method]
        print(f"{method:<20}{iou:>12.6f}{boundary_f1:>25.6f}")

    results_path = args.output_root / "results.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["method", "mean_iou", "mean_boundary_f1", "num_images", "boundary_tolerance"])
        for method in ("CNN", "Fixed MRF", "Adaptive MRF"):
            iou, boundary_f1 = metrics_by_method[method]
            writer.writerow([method, f"{iou:.10f}", f"{boundary_f1:.10f}", len(indices), args.tolerance])
    print(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()

"""Run edge-guided adaptive MRF refinement on an Oxford-IIIT Pet image."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_mrf import refine_with_adaptive_mrf
from src.cnn_segmentation import predict_pet_segmentation
from src.dataset import get_oxford_pet_dataset
from src.visualization import save_adaptive_mrf_comparison_figure


def main() -> None:
    """Run CNN inference, adaptive-MRF refinement, and save all outputs."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "adaptive_mrf")
    parser.add_argument("--figures-output", type=Path, default=PROJECT_ROOT / "outputs" / "figures")
    parser.add_argument("--split", choices=("trainval", "test"), default="trainval")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--lambda-min", type=float, default=1.0)
    parser.add_argument("--lambda-max", type=float, default=5.0)
    parser.add_argument("--beta", type=float, default=0.01)
    args = parser.parse_args()

    dataset = get_oxford_pet_dataset(root=args.root, split=args.split, download=True)
    if not 0 <= args.index < len(dataset):
        parser.error(f"--index must be between 0 and {len(dataset) - 1}")

    image, ground_truth_mask = dataset[args.index]
    cnn_result = predict_pet_segmentation(image)
    adaptive_mask, edge_map, lambda_map = refine_with_adaptive_mrf(
        image=image,
        foreground_probability=cnn_result.foreground_probability,
        lambda_min=args.lambda_min,
        lambda_max=args.lambda_max,
        beta=args.beta,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    mask_path = args.output / f"sample_{args.index:04d}_adaptive_mrf_mask.png"
    edge_path = args.output / f"sample_{args.index:04d}_edge_map.png"
    lambda_path = args.output / f"sample_{args.index:04d}_lambda_map.npy"
    lambda_image_path = args.output / f"sample_{args.index:04d}_lambda_map.png"

    if not cv2.imwrite(str(mask_path), adaptive_mask):
        raise OSError(f"Could not write adaptive-MRF mask to {mask_path}")
    edge_image = np.clip(edge_map * 255.0, 0, 255).astype(np.uint8)
    if not cv2.imwrite(str(edge_path), edge_image):
        raise OSError(f"Could not write edge map to {edge_path}")
    np.save(lambda_path, lambda_map)
    lambda_range = max(args.lambda_max - args.lambda_min, 1e-12)
    lambda_image = np.clip(
        (lambda_map - args.lambda_min) / lambda_range * 255.0,
        0,
        255,
    ).astype(np.uint8)
    if not cv2.imwrite(str(lambda_image_path), lambda_image):
        raise OSError(f"Could not write lambda map visualization to {lambda_image_path}")

    figure_path = args.figures_output / f"sample_{args.index:04d}_adaptive_mrf_comparison.png"
    save_adaptive_mrf_comparison_figure(
        image=image,
        cnn_mask=cnn_result.binary_mask,
        edge_map=edge_map,
        lambda_map=lambda_map,
        adaptive_mrf_mask=adaptive_mask,
        ground_truth_mask=ground_truth_mask,
        output_path=figure_path,
        lambda_min=args.lambda_min,
        lambda_max=args.lambda_max,
    )

    for path in (mask_path, edge_path, lambda_path, lambda_image_path, figure_path):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()

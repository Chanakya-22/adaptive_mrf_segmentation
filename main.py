"""Run the complete CNN, fixed-MRF, and adaptive-MRF comparison pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.adaptive_mrf import refine_with_adaptive_mrf
from src.cnn_segmentation import load_deeplabv3, predict_pet_segmentation
from src.dataset import get_oxford_pet_dataset
from src.edge_detection import compute_adaptive_lambda, compute_edge_map
from src.mrf import refine_with_fixed_mrf
from src.visualization import save_end_to_end_comparison_figure


PROJECT_ROOT = Path(__file__).resolve().parent


def _save_grayscale_png(path: Path, image: np.ndarray) -> None:
    """Write a grayscale NumPy image and fail loudly if OpenCV cannot save it."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write output to {path}")


def main() -> None:
    """Process deterministic Oxford Pet test samples through all three methods."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--num-images",
        type=int,
        default=1,
        help="Number of test images to process (default: 1)",
    )
    parser.add_argument("--lambda-value", type=float, default=5.0)
    parser.add_argument("--lambda-min", type=float, default=1.0)
    parser.add_argument("--lambda-max", type=float, default=5.0)
    parser.add_argument("--beta", type=float, default=0.01)
    args = parser.parse_args()
    if args.num_images < 1:
        parser.error("--num-images must be at least 1")

    data_root = PROJECT_ROOT / "data" / "raw"
    cnn_output = PROJECT_ROOT / "outputs" / "cnn"
    fixed_output = PROJECT_ROOT / "outputs" / "fixed_mrf"
    adaptive_output = PROJECT_ROOT / "outputs" / "adaptive_mrf"
    figures_output = PROJECT_ROOT / "outputs" / "figures"
    dataset = get_oxford_pet_dataset(root=data_root, split="test", download=True)
    count = min(args.num_images, len(dataset))
    model, weights, device = load_deeplabv3()
    failed_indices: list[int] = []

    for index in range(count):
        print(f"Processing image {index + 1}/{count}")
        try:
            image, ground_truth_mask = dataset[index]
            cnn_result = predict_pet_segmentation(
                image,
                model=model,
                weights=weights,
                device=device,
            )
            fixed_mask = refine_with_fixed_mrf(
                image,
                cnn_result.foreground_probability,
                lambda_value=args.lambda_value,
                beta=args.beta,
            )
            edge_map = compute_edge_map(image)
            lambda_map = compute_adaptive_lambda(
                edge_map,
                lambda_min=args.lambda_min,
                lambda_max=args.lambda_max,
            )
            adaptive_mask, adaptive_edge_map, adaptive_lambda_map = refine_with_adaptive_mrf(
                image,
                cnn_result.foreground_probability,
                lambda_min=args.lambda_min,
                lambda_max=args.lambda_max,
                beta=args.beta,
            )

            # Use the adaptive method's returned maps for the saved comparison so
            # the figure exactly represents the graph-cut run's inputs.
            if not np.array_equal(edge_map, adaptive_edge_map) or not np.array_equal(lambda_map, adaptive_lambda_map):
                raise ValueError("Adaptive edge or lambda maps differ from precomputed maps")
            shape = np.asarray(image).shape[:2]
            arrays = (cnn_result.binary_mask, fixed_mask, edge_map, lambda_map, adaptive_mask, ground_truth_mask)
            if any(np.asarray(array).shape != shape for array in arrays):
                raise ValueError("Pipeline outputs do not share the source image dimensions")

            stem = f"sample_{index:04d}"
            _save_grayscale_png(cnn_output / f"{stem}_cnn_mask.png", (cnn_result.binary_mask * 255).astype(np.uint8))
            _save_grayscale_png(fixed_output / f"{stem}_fixed_mrf_mask.png", fixed_mask)
            _save_grayscale_png(adaptive_output / f"{stem}_adaptive_mrf_mask.png", adaptive_mask)
            _save_grayscale_png(adaptive_output / f"{stem}_edge_map.png", np.clip(edge_map * 255, 0, 255).astype(np.uint8))
            np.save(adaptive_output / f"{stem}_lambda_map.npy", lambda_map.astype(np.float32))
            lambda_range = max(args.lambda_max - args.lambda_min, 1e-12)
            lambda_image = np.clip((lambda_map - args.lambda_min) / lambda_range * 255, 0, 255).astype(np.uint8)
            _save_grayscale_png(adaptive_output / f"{stem}_lambda_map.png", lambda_image)
            save_end_to_end_comparison_figure(
                image,
                cnn_result.binary_mask,
                fixed_mask,
                edge_map,
                lambda_map,
                adaptive_mask,
                ground_truth_mask,
                figures_output / f"{stem}_end_to_end_comparison.png",
                lambda_min=args.lambda_min,
                lambda_max=args.lambda_max,
            )
        except Exception as error:
            failed_indices.append(index)
            print(f"Failed image {index + 1}/{count}: {error}")

    print("CNN completed")
    print("Fixed MRF completed")
    print("Adaptive MRF completed")
    print("Results saved to outputs/")
    if failed_indices:
        print(f"Failed image indices: {failed_indices}")


if __name__ == "__main__":
    main()

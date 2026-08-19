"""Run fixed-lambda MRF refinement on one Oxford-IIIT Pet image."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cnn_segmentation import predict_pet_segmentation
from src.dataset import get_oxford_pet_dataset
from src.mrf import refine_with_fixed_mrf
from src.visualization import save_fixed_mrf_comparison_figure


def main() -> None:
    """Run CNN inference, fixed-MRF refinement, and save both outputs."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "fixed_mrf")
    parser.add_argument("--figures-output", type=Path, default=PROJECT_ROOT / "outputs" / "figures")
    parser.add_argument("--split", choices=("trainval", "test"), default="trainval")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--lambda-value", type=float, default=5.0)
    parser.add_argument("--beta", type=float, default=0.01)
    args = parser.parse_args()

    dataset = get_oxford_pet_dataset(root=args.root, split=args.split, download=True)
    if not 0 <= args.index < len(dataset):
        parser.error(f"--index must be between 0 and {len(dataset) - 1}")

    image, ground_truth_mask = dataset[args.index]
    cnn_result = predict_pet_segmentation(image)
    fixed_mrf_mask = refine_with_fixed_mrf(
        image=image,
        foreground_probability=cnn_result.foreground_probability,
        lambda_value=args.lambda_value,
        beta=args.beta,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    mask_path = args.output / f"sample_{args.index:04d}_fixed_mrf_mask.png"
    # OpenCV writes the binary NumPy mask as grayscale PNG values 0 or 255.
    if not cv2.imwrite(str(mask_path), fixed_mrf_mask):
        raise OSError(f"Could not write fixed-MRF mask to {mask_path}")

    figure_path = args.figures_output / f"sample_{args.index:04d}_fixed_mrf_comparison.png"
    save_fixed_mrf_comparison_figure(
        image=image,
        cnn_mask=cnn_result.binary_mask,
        fixed_mrf_mask=fixed_mrf_mask,
        ground_truth_mask=ground_truth_mask,
        output_path=figure_path,
    )
    print(f"Saved {mask_path}")
    print(f"Saved {figure_path}")


if __name__ == "__main__":
    main()

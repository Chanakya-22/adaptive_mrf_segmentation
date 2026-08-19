"""Run the pretrained CNN segmentation baseline on Oxford-IIIT Pet images."""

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
from src.visualization import save_cnn_comparison_figure


def main() -> None:
    """Load samples, run CNN inference, and save binary masks as PNG files."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "cnn")
    parser.add_argument("--split", choices=("trainval", "test"), default="trainval")
    parser.add_argument("--num-images", type=int, default=1)
    args = parser.parse_args()

    if args.num_images < 1:
        parser.error("--num-images must be at least 1")

    dataset = get_oxford_pet_dataset(root=args.root, split=args.split, download=True)
    args.output.mkdir(parents=True, exist_ok=True)
    figures_output = PROJECT_ROOT / "outputs" / "figures"

    for index in range(min(args.num_images, len(dataset))):
        image, ground_truth_mask = dataset[index]
        result = predict_pet_segmentation(image)

        output_path = args.output / f"sample_{index:04d}_mask.png"
        # OpenCV expects a uint8 image; convert binary {0, 1} to PNG {0, 255}.
        mask_image = (result.binary_mask * 255).astype("uint8")
        if not cv2.imwrite(str(output_path), mask_image):
            raise OSError(f"Could not write CNN mask to {output_path}")
        print(f"Saved {output_path}")

        figure_path = figures_output / f"sample_{index:04d}_cnn_comparison.png"
        save_cnn_comparison_figure(
            image=image,
            foreground_probability=result.foreground_probability,
            binary_mask=result.binary_mask,
            ground_truth_mask=ground_truth_mask,
            output_path=figure_path,
        )
        print(f"Saved {figure_path}")


if __name__ == "__main__":
    main()

"""Download and verify the Oxford-IIIT Pet segmentation dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import get_oxford_pet_dataset


def main() -> None:
    """Download the dataset and verify one image-mask sample."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--split", choices=("trainval", "test"), default="trainval")
    args = parser.parse_args()

    dataset = get_oxford_pet_dataset(root=args.root, split=args.split, download=True)
    image, mask = dataset[0]
    print(f"Loaded {len(dataset)} samples from {args.root}")
    print(f"Image: mode={image.mode}, size={image.size}")
    print(f"Mask: shape={mask.shape}, dtype={mask.dtype}, values={sorted(set(mask.flat))}")


if __name__ == "__main__":
    main()
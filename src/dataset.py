"""Oxford-IIIT Pet image and binary segmentation-mask handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from torchvision.datasets import OxfordIIITPet


class OxfordPetBinarySegmentation(OxfordIIITPet):
	"""Oxford-IIIT Pet samples with trimaps converted to binary pet masks.

	The source trimap uses value 1 for pet foreground, value 2 for background,
	and value 3 for the boundary. This project treats only value 1 as
	foreground and everything else as background.
	"""

	def __init__(
		self,
		root: str | Path,
		split: str = "trainval",
		download: bool = True,
	) -> None:
		super().__init__(
			root=str(root),
			split=split,
			target_types="segmentation",
			download=download,
		)

	def __getitem__(self, index: int) -> tuple[Image.Image, np.ndarray]:
		image, trimap = super().__getitem__(index)
		image = image.convert("RGB")

		# The trimap is converted to HxW NumPy data; values are 0 or 1.
		trimap_array = np.asarray(trimap, dtype=np.uint8)
		binary_mask = (trimap_array == 1).astype(np.uint8)

		if image.size != (binary_mask.shape[1], binary_mask.shape[0]):
			raise ValueError("Image and segmentation mask dimensions do not match")

		return image, binary_mask


def get_oxford_pet_dataset(
	root: str | Path = "data/raw",
	split: str = "trainval",
	download: bool = True,
) -> OxfordPetBinarySegmentation:
	"""Create an Oxford-IIIT Pet binary segmentation dataset.

	The torchvision dataset downloads image and trimap archives automatically
	when ``download`` is true and the files are not already available.
	"""

	return OxfordPetBinarySegmentation(root=root, split=split, download=download)


def load_oxford_pet_sample(
	root: str | Path = "data/raw",
	index: int = 0,
	split: str = "trainval",
	download: bool = True,
) -> tuple[Image.Image, np.ndarray]:
	"""Load one RGB image and its binary ground-truth mask."""

	dataset = get_oxford_pet_dataset(root=root, split=split, download=download)
	if not 0 <= index < len(dataset):
		raise IndexError(f"Sample index {index} is outside dataset size {len(dataset)}")
	return dataset[index]

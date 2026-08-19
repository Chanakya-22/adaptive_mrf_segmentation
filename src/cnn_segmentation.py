"""Pretrained DeepLabV3 inference for binary pet segmentation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torchvision.models.segmentation import (
	DeepLabV3,
	DeepLabV3_ResNet50_Weights,
	deeplabv3_resnet50,
)


@dataclass(frozen=True)
class SegmentationResult:
	"""CNN outputs restored to the input image's spatial dimensions."""

	foreground_probability: np.ndarray
	background_probability: np.ndarray
	binary_mask: np.ndarray


def select_device() -> torch.device:
	"""Select CUDA when available and CPU otherwise."""

	return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_deeplabv3(
	device: torch.device | None = None,
) -> tuple[DeepLabV3, object, torch.device]:
	"""Load official pretrained DeepLabV3 weights without training."""

	selected_device = device or select_device()
	weights = DeepLabV3_ResNet50_Weights.DEFAULT
	model = deeplabv3_resnet50(weights=weights)
	model = model.to(selected_device)
	model.eval()
	return model, weights, selected_device


def _find_pet_class_indices(categories: list[str]) -> tuple[int, int]:
	"""Find cat and dog indices from the weights metadata categories."""

	normalized = {category.strip().lower(): index for index, category in enumerate(categories)}
	try:
		return normalized["cat"], normalized["dog"]
	except KeyError as error:
		raise ValueError("Pretrained weights metadata does not contain cat and dog classes") from error


@torch.inference_mode()
def predict_pet_segmentation(
	image: Image.Image,
	model: DeepLabV3 | None = None,
	weights: DeepLabV3_ResNet50_Weights | None = None,
	device: torch.device | None = None,
	threshold: float = 0.5,
) -> SegmentationResult:
	"""Run pretrained DeepLabV3 and return binary pet probabilities and mask."""

	if image.mode != "RGB":
		image = image.convert("RGB")

	if model is None or weights is None:
		model, weights, selected_device = load_deeplabv3(device=device)
	else:
		selected_device = device or next(model.parameters()).device

	preprocess = weights.transforms()
	input_tensor = preprocess(image).unsqueeze(0).to(selected_device)
	output = model(input_tensor)["out"]

	# Model logits are [1, classes, h, w]; restore them to [1, classes, H, W].
	height, width = image.height, image.width
	logits = torch.nn.functional.interpolate(
		output,
		size=(height, width),
		mode="bilinear",
		align_corners=False,
	)
	class_probabilities = torch.softmax(logits, dim=1)

	categories = list(weights.meta["categories"])
	cat_index, dog_index = _find_pet_class_indices(categories)
	foreground_probability_tensor = (
		class_probabilities[:, cat_index] + class_probabilities[:, dog_index]
	)
	background_probability_tensor = 1.0 - foreground_probability_tensor
	binary_mask_tensor = foreground_probability_tensor >= threshold

	# Remove batch dimensions and move tensors to CPU before NumPy conversion.
	foreground_probability = foreground_probability_tensor[0].cpu().numpy().astype(np.float32)
	background_probability = background_probability_tensor[0].cpu().numpy().astype(np.float32)
	binary_mask = binary_mask_tensor[0].cpu().numpy().astype(np.uint8)

	return SegmentationResult(
		foreground_probability=foreground_probability,
		background_probability=background_probability,
		binary_mask=binary_mask,
	)

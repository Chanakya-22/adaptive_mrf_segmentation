"""Visualization utilities for CNN segmentation results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _as_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
	"""Convert an RGB PIL image or HxWx3 array to a displayable NumPy array."""

	image_array = np.asarray(image)
	if image_array.ndim != 3 or image_array.shape[2] != 3:
		raise ValueError("Original image must have shape (height, width, 3)")
	return image_array


def _validate_spatial_dimensions(
	image_array: np.ndarray,
	foreground_probability: np.ndarray,
	binary_mask: np.ndarray,
	ground_truth_mask: np.ndarray,
) -> None:
	"""Ensure all visualized arrays share the same height and width."""

	image_shape = image_array.shape[:2]
	for name, array in (
		("CNN foreground probability", foreground_probability),
		("CNN segmentation mask", binary_mask),
		("ground-truth mask", ground_truth_mask),
	):
		if np.asarray(array).shape != image_shape:
			raise ValueError(
				f"{name} shape {np.asarray(array).shape} does not match image shape {image_shape}"
			)


def _as_binary_display_array(mask: np.ndarray) -> np.ndarray:
	"""Normalize binary masks represented as either 0/1 or 0/255."""

	mask_array = np.asarray(mask)
	if mask_array.max(initial=0) > 1:
		return mask_array / 255.0
	return mask_array


def create_cnn_comparison_figure(
	image: Image.Image | np.ndarray,
	foreground_probability: np.ndarray,
	binary_mask: np.ndarray,
	ground_truth_mask: np.ndarray,
) -> tuple[plt.Figure, np.ndarray[Any, Any]]:
	"""Create a four-panel comparison figure for one CNN prediction."""

	image_array = _as_rgb_array(image)
	foreground_probability = np.asarray(foreground_probability)
	binary_mask = np.asarray(binary_mask)
	ground_truth_mask = np.asarray(ground_truth_mask)
	_validate_spatial_dimensions(
		image_array,
		foreground_probability,
		binary_mask,
		ground_truth_mask,
	)

	figure, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
	axes[0].imshow(image_array)
	axes[0].set_title("Original")
	axes[1].imshow(foreground_probability, cmap="viridis", vmin=0.0, vmax=1.0)
	axes[1].set_title("CNN Foreground Probability")
	axes[2].imshow(binary_mask, cmap="gray", vmin=0, vmax=1)
	axes[2].set_title("CNN Segmentation")
	axes[3].imshow(ground_truth_mask, cmap="gray", vmin=0, vmax=1)
	axes[3].set_title("Ground Truth")

	for axis in axes:
		axis.axis("off")

	return figure, axes


def save_cnn_comparison_figure(
	image: Image.Image | np.ndarray,
	foreground_probability: np.ndarray,
	binary_mask: np.ndarray,
	ground_truth_mask: np.ndarray,
	output_path: str | Path,
) -> Path:
	"""Save a CNN comparison figure as a single PNG and return its path."""

	output_path = Path(output_path)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	figure, _ = create_cnn_comparison_figure(
		image=image,
		foreground_probability=foreground_probability,
		binary_mask=binary_mask,
		ground_truth_mask=ground_truth_mask,
	)
	try:
		figure.savefig(output_path, format="png", dpi=150)
	finally:
		plt.close(figure)
	return output_path


def create_fixed_mrf_comparison_figure(
	image: Image.Image | np.ndarray,
	cnn_mask: np.ndarray,
	fixed_mrf_mask: np.ndarray,
	ground_truth_mask: np.ndarray,
) -> tuple[plt.Figure, np.ndarray[Any, Any]]:
	"""Create a four-panel comparison figure for fixed-MRF refinement."""

	image_array = _as_rgb_array(image)
	cnn_mask = np.asarray(cnn_mask)
	fixed_mrf_mask = np.asarray(fixed_mrf_mask)
	ground_truth_mask = np.asarray(ground_truth_mask)
	image_shape = image_array.shape[:2]
	for name, array in (
		("CNN mask", cnn_mask),
		("fixed-lambda MRF mask", fixed_mrf_mask),
		("ground-truth mask", ground_truth_mask),
	):
		if array.shape != image_shape:
			raise ValueError(
				f"{name} shape {array.shape} does not match image shape {image_shape}"
			)

	figure, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
	axes[0].imshow(image_array)
	axes[0].set_title("Original")
	axes[1].imshow(_as_binary_display_array(cnn_mask), cmap="gray", vmin=0, vmax=1)
	axes[1].set_title("CNN Mask")
	axes[2].imshow(_as_binary_display_array(fixed_mrf_mask), cmap="gray", vmin=0, vmax=1)
	axes[2].set_title("Fixed-lambda MRF Mask")
	axes[3].imshow(_as_binary_display_array(ground_truth_mask), cmap="gray", vmin=0, vmax=1)
	axes[3].set_title("Ground Truth")

	for axis in axes:
		axis.axis("off")

	return figure, axes


def save_fixed_mrf_comparison_figure(
	image: Image.Image | np.ndarray,
	cnn_mask: np.ndarray,
	fixed_mrf_mask: np.ndarray,
	ground_truth_mask: np.ndarray,
	output_path: str | Path,
) -> Path:
	"""Save a fixed-MRF comparison figure as a single PNG."""

	output_path = Path(output_path)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	figure, _ = create_fixed_mrf_comparison_figure(
		image=image,
		cnn_mask=cnn_mask,
		fixed_mrf_mask=fixed_mrf_mask,
		ground_truth_mask=ground_truth_mask,
	)
	try:
		figure.savefig(output_path, format="png", dpi=150)
	finally:
		plt.close(figure)
	return output_path


def create_adaptive_mrf_comparison_figure(
	image: Image.Image | np.ndarray,
	cnn_mask: np.ndarray,
	edge_map: np.ndarray,
	lambda_map: np.ndarray,
	adaptive_mrf_mask: np.ndarray,
	ground_truth_mask: np.ndarray,
	lambda_min: float = 1.0,
	lambda_max: float = 5.0,
) -> tuple[plt.Figure, np.ndarray[Any, Any]]:
	"""Create a six-panel comparison figure for adaptive-MRF refinement."""

	image_array = _as_rgb_array(image)
	arrays = (
		("CNN mask", np.asarray(cnn_mask)),
		("edge map", np.asarray(edge_map)),
		("lambda map", np.asarray(lambda_map)),
		("adaptive MRF mask", np.asarray(adaptive_mrf_mask)),
		("ground-truth mask", np.asarray(ground_truth_mask)),
	)
	image_shape = image_array.shape[:2]
	for name, array in arrays:
		if array.shape != image_shape:
			raise ValueError(
				f"{name} shape {array.shape} does not match image shape {image_shape}"
			)
	if lambda_min > lambda_max:
		raise ValueError("lambda_min must not exceed lambda_max")

	figure, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
	axes = axes.ravel()
	axes[0].imshow(image_array)
	axes[0].set_title("Original")
	axes[1].imshow(_as_binary_display_array(cnn_mask), cmap="gray", vmin=0, vmax=1)
	axes[1].set_title("CNN Mask")
	axes[2].imshow(edge_map, cmap="gray", vmin=0.0, vmax=1.0)
	axes[2].set_title("Edge Map")
	axes[3].imshow(lambda_map, cmap="viridis", vmin=lambda_min, vmax=lambda_max)
	axes[3].set_title("Adaptive Lambda Map")
	axes[4].imshow(_as_binary_display_array(adaptive_mrf_mask), cmap="gray", vmin=0, vmax=1)
	axes[4].set_title("Adaptive MRF Mask")
	axes[5].imshow(_as_binary_display_array(ground_truth_mask), cmap="gray", vmin=0, vmax=1)
	axes[5].set_title("Ground Truth")

	for axis in axes:
		axis.axis("off")

	return figure, axes


def save_adaptive_mrf_comparison_figure(
	image: Image.Image | np.ndarray,
	cnn_mask: np.ndarray,
	edge_map: np.ndarray,
	lambda_map: np.ndarray,
	adaptive_mrf_mask: np.ndarray,
	ground_truth_mask: np.ndarray,
	output_path: str | Path,
	lambda_min: float = 1.0,
	lambda_max: float = 5.0,
) -> Path:
	"""Save an adaptive-MRF comparison figure as a single PNG."""

	output_path = Path(output_path)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	figure, _ = create_adaptive_mrf_comparison_figure(
		image=image,
		cnn_mask=cnn_mask,
		edge_map=edge_map,
		lambda_map=lambda_map,
		adaptive_mrf_mask=adaptive_mrf_mask,
		ground_truth_mask=ground_truth_mask,
		lambda_min=lambda_min,
		lambda_max=lambda_max,
	)
	try:
		figure.savefig(output_path, format="png", dpi=150)
	finally:
		plt.close(figure)
	return output_path


def create_end_to_end_comparison_figure(
	image: Image.Image | np.ndarray,
	cnn_mask: np.ndarray,
	fixed_mrf_mask: np.ndarray,
	edge_map: np.ndarray,
	lambda_map: np.ndarray,
	adaptive_mrf_mask: np.ndarray,
	ground_truth_mask: np.ndarray,
	lambda_min: float = 1.0,
	lambda_max: float = 5.0,
) -> tuple[plt.Figure, np.ndarray[Any, Any]]:
	"""Create the complete CNN, fixed-MRF, and adaptive-MRF comparison."""

	image_array = _as_rgb_array(image)
	arrays = (
		("CNN mask", np.asarray(cnn_mask)),
		("fixed MRF mask", np.asarray(fixed_mrf_mask)),
		("edge map", np.asarray(edge_map)),
		("adaptive lambda map", np.asarray(lambda_map)),
		("adaptive MRF mask", np.asarray(adaptive_mrf_mask)),
		("ground-truth mask", np.asarray(ground_truth_mask)),
	)
	image_shape = image_array.shape[:2]
	for name, array in arrays:
		if array.shape != image_shape:
			raise ValueError(
				f"{name} shape {array.shape} does not match image shape {image_shape}"
			)
	if lambda_min > lambda_max:
		raise ValueError("lambda_min must not exceed lambda_max")

	figure, axes = plt.subplots(2, 4, figsize=(18, 9), constrained_layout=True)
	axes = axes.ravel()
	axes[0].imshow(image_array)
	axes[0].set_title("Original")
	axes[1].imshow(_as_binary_display_array(cnn_mask), cmap="gray", vmin=0, vmax=1)
	axes[1].set_title("CNN")
	axes[2].imshow(_as_binary_display_array(fixed_mrf_mask), cmap="gray", vmin=0, vmax=1)
	axes[2].set_title("Fixed MRF")
	axes[3].imshow(edge_map, cmap="gray", vmin=0.0, vmax=1.0)
	axes[3].set_title("Edge Map")
	axes[4].imshow(lambda_map, cmap="viridis", vmin=lambda_min, vmax=lambda_max)
	axes[4].set_title("Adaptive Lambda")
	axes[5].imshow(_as_binary_display_array(adaptive_mrf_mask), cmap="gray", vmin=0, vmax=1)
	axes[5].set_title("Adaptive MRF")
	axes[6].imshow(_as_binary_display_array(ground_truth_mask), cmap="gray", vmin=0, vmax=1)
	axes[6].set_title("Ground Truth")
	axes[7].axis("off")

	for axis in axes:
		axis.axis("off")

	return figure, axes


def save_end_to_end_comparison_figure(
	image: Image.Image | np.ndarray,
	cnn_mask: np.ndarray,
	fixed_mrf_mask: np.ndarray,
	edge_map: np.ndarray,
	lambda_map: np.ndarray,
	adaptive_mrf_mask: np.ndarray,
	ground_truth_mask: np.ndarray,
	output_path: str | Path,
	lambda_min: float = 1.0,
	lambda_max: float = 5.0,
) -> Path:
	"""Save the complete pipeline comparison as one PNG figure."""

	output_path = Path(output_path)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	figure, _ = create_end_to_end_comparison_figure(
		image=image,
		cnn_mask=cnn_mask,
		fixed_mrf_mask=fixed_mrf_mask,
		edge_map=edge_map,
		lambda_map=lambda_map,
		adaptive_mrf_mask=adaptive_mrf_mask,
		ground_truth_mask=ground_truth_mask,
		lambda_min=lambda_min,
		lambda_max=lambda_max,
	)
	try:
		figure.savefig(output_path, format="png", dpi=150)
	finally:
		plt.close(figure)
	return output_path

"""OpenCV edge maps and spatially adaptive smoothness weights."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _as_rgb_uint8(image: Any) -> np.ndarray:
	"""Convert an RGB image-like object to an HxWx3 uint8 array."""

	if hasattr(image, "convert"):
		image = image.convert("RGB")
	image_array = np.asarray(image)
	if image_array.ndim != 3 or image_array.shape[2] != 3:
		raise ValueError("image must have shape (height, width, 3)")
	if image_array.dtype == np.uint8:
		return image_array
	if np.issubdtype(image_array.dtype, np.floating) and np.nanmax(image_array) <= 1.0:
		image_array = image_array * 255.0
	return np.clip(image_array, 0.0, 255.0).astype(np.uint8)


def compute_edge_map(image: Any) -> np.ndarray:
	"""Compute a normalized Canny edge map from an RGB image.

	Returns an ``(height, width)`` float32 array where 0 means no detected edge
	and 1 means a detected edge pixel.
	"""

	rgb_image = _as_rgb_uint8(image)
	gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
	edges = cv2.Canny(gray_image, threshold1=100, threshold2=200)
	return (edges.astype(np.float32) / 255.0).astype(np.float32, copy=False)


def compute_adaptive_lambda(
	edge_map: np.ndarray,
	lambda_min: float = 1.0,
	lambda_max: float = 5.0,
) -> np.ndarray:
	"""Map edge strength to spatially varying MRF smoothness weights.

	Homogeneous pixels use a high lambda for stronger smoothing, while edge
	pixels use a low lambda to preserve likely object boundaries.
	"""

	edge_map = np.asarray(edge_map, dtype=np.float32)
	if edge_map.ndim != 2:
		raise ValueError("edge_map must have shape (height, width)")
	if not np.all(np.isfinite(edge_map)) or np.any((edge_map < 0.0) | (edge_map > 1.0)):
		raise ValueError("edge_map values must be finite and in the range [0, 1]")
	if not np.isfinite(lambda_min) or not np.isfinite(lambda_max):
		raise ValueError("lambda_min and lambda_max must be finite")
	if lambda_min < 0.0 or lambda_max < lambda_min:
		raise ValueError("lambda values must satisfy 0 <= lambda_min <= lambda_max")

	lambda_map = lambda_max - (lambda_max - lambda_min) * edge_map
	return lambda_map.astype(np.float32, copy=False)

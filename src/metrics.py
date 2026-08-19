"""Quantitative metrics for binary segmentation comparisons."""

from __future__ import annotations

import cv2
import numpy as np


def _as_binary_mask(mask: np.ndarray) -> np.ndarray:
	"""Convert a mask with 0/1 or 0/255 values into a boolean array."""

	mask_array = np.asarray(mask)
	if mask_array.ndim != 2:
		raise ValueError("segmentation masks must have shape (height, width)")
	return mask_array > 0


def binary_iou(prediction: np.ndarray, ground_truth: np.ndarray) -> float:
	"""Calculate intersection-over-union for two binary masks."""

	prediction_mask = _as_binary_mask(prediction)
	ground_truth_mask = _as_binary_mask(ground_truth)
	if prediction_mask.shape != ground_truth_mask.shape:
		raise ValueError(
			f"prediction shape {prediction_mask.shape} does not match "
			f"ground-truth shape {ground_truth_mask.shape}"
		)

	intersection = np.logical_and(prediction_mask, ground_truth_mask).sum(dtype=np.int64)
	union = np.logical_or(prediction_mask, ground_truth_mask).sum(dtype=np.int64)
	if union == 0:
		return 1.0
	return float(intersection / union)


def _extract_boundary(mask: np.ndarray) -> np.ndarray:
	"""Extract one-pixel binary boundaries using an OpenCV morphological gradient."""

	binary_mask = _as_binary_mask(mask).astype(np.uint8) * 255
	kernel = np.ones((3, 3), dtype=np.uint8)
	return cv2.morphologyEx(binary_mask, cv2.MORPH_GRADIENT, kernel) > 0


def boundary_f_score(
	prediction: np.ndarray,
	ground_truth: np.ndarray,
	tolerance: int = 2,
) -> tuple[float, float, float]:
	"""Calculate boundary precision, recall, and F1 with pixel tolerance.

	A predicted boundary pixel is correct when it falls within ``tolerance``
	pixels of any ground-truth boundary pixel, and vice versa for recall.
	"""

	prediction_mask = _as_binary_mask(prediction)
	ground_truth_mask = _as_binary_mask(ground_truth)
	if prediction_mask.shape != ground_truth_mask.shape:
		raise ValueError(
			f"prediction shape {prediction_mask.shape} does not match "
			f"ground-truth shape {ground_truth_mask.shape}"
		)
	if not isinstance(tolerance, (int, np.integer)) or tolerance < 0:
		raise ValueError("tolerance must be a non-negative integer")

	prediction_boundary = _extract_boundary(prediction_mask)
	ground_truth_boundary = _extract_boundary(ground_truth_mask)
	prediction_count = int(prediction_boundary.sum())
	ground_truth_count = int(ground_truth_boundary.sum())
	if prediction_count == 0 and ground_truth_count == 0:
		return 1.0, 1.0, 1.0
	if prediction_count == 0 or ground_truth_count == 0:
		return 0.0, 0.0, 0.0

	kernel_size = 2 * int(tolerance) + 1
	dilation_kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
	dilated_ground_truth = cv2.dilate(ground_truth_boundary.astype(np.uint8), dilation_kernel) > 0
	dilated_prediction = cv2.dilate(prediction_boundary.astype(np.uint8), dilation_kernel) > 0

	matched_prediction = np.logical_and(prediction_boundary, dilated_ground_truth).sum()
	matched_ground_truth = np.logical_and(ground_truth_boundary, dilated_prediction).sum()
	precision = float(matched_prediction / prediction_count)
	recall = float(matched_ground_truth / ground_truth_count)
	if precision + recall == 0.0:
		f1 = 0.0
	else:
		f1 = 2.0 * precision * recall / (precision + recall)
	return precision, recall, float(f1)


# Descriptive aliases for callers that prefer compute-style metric names.
compute_binary_iou = binary_iou
compute_boundary_f_score = boundary_f_score

"""Edge-guided spatially adaptive binary MRF refinement."""

from __future__ import annotations

from typing import Any

import maxflow
import numpy as np

from src.edge_detection import compute_adaptive_lambda, compute_edge_map


def _as_rgb_array(image: Any) -> np.ndarray:
	"""Convert an image-like object to an HxWx3 RGB float32 array."""

	if hasattr(image, "convert"):
		image = image.convert("RGB")
	image_array = np.asarray(image)
	if image_array.ndim != 3 or image_array.shape[2] != 3:
		raise ValueError("image must have shape (height, width, 3)")
	return image_array.astype(np.float32, copy=False)


def refine_with_adaptive_mrf(
	image: Any,
	foreground_probability: np.ndarray,
	lambda_min: float = 1.0,
	lambda_max: float = 5.0,
	beta: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Refine CNN probabilities with edge-guided adaptive MRF smoothness.

	Returns the refined 0/255 mask, normalized edge map, and per-pixel lambda
	map. High lambda in homogeneous regions encourages stronger smoothing;
	low lambda near edges improves boundary preservation.
	"""

	image_array = _as_rgb_array(image)
	foreground_probability = np.asarray(foreground_probability, dtype=np.float64)
	height, width = image_array.shape[:2]
	if foreground_probability.shape != (height, width):
		raise ValueError(
			"foreground_probability shape "
			f"{foreground_probability.shape} does not match image shape {(height, width)}"
		)
	if not np.all(np.isfinite(foreground_probability)):
		raise ValueError("foreground_probability must contain only finite values")
	if np.any((foreground_probability < 0.0) | (foreground_probability > 1.0)):
		raise ValueError("foreground_probability values must be in the range [0, 1]")
	if beta < 0.0 or not np.isfinite(beta):
		raise ValueError("beta must be finite and non-negative")

	edge_map = compute_edge_map(image)
	if edge_map.shape != (height, width):
		raise ValueError("edge_map dimensions do not match the image")
	lambda_map = compute_adaptive_lambda(
		edge_map,
		lambda_min=lambda_min,
		lambda_max=lambda_max,
	)

	epsilon = 1e-10
	background_probability = 1.0 - foreground_probability
	# Unary costs penalize assigning a label with low CNN probability.
	background_cost = -np.log(background_probability + epsilon)
	foreground_cost = -np.log(foreground_probability + epsilon)

	graph = maxflow.GraphFloat()
	node_ids = graph.add_grid_nodes((height, width))
	for row in range(height):
		for column in range(width):
			node = int(node_ids[row, column])

			# Source side is background and sink side is foreground. As in the
			# fixed MRF, add_tedge(source->node, node->sink) receives the
			# foreground cost first so each cut pays its selected unary cost.
			graph.add_tedge(node, float(foreground_cost[row, column]), float(background_cost[row, column]))

			# Each right/down edge represents one undirected 4-connected Potts
			# term. Average endpoint lambdas weaken smoothing at detected edges.
			if column + 1 < width:
				color_difference = image_array[row, column] - image_array[row, column + 1]
				lambda_ij = (lambda_map[row, column] + lambda_map[row, column + 1]) / 2.0
				pairwise_weight = lambda_ij * np.exp(-beta * np.dot(color_difference, color_difference))
				graph.add_edge(node, int(node_ids[row, column + 1]), float(pairwise_weight), float(pairwise_weight))
			if row + 1 < height:
				color_difference = image_array[row, column] - image_array[row + 1, column]
				lambda_ij = (lambda_map[row, column] + lambda_map[row + 1, column]) / 2.0
				pairwise_weight = lambda_ij * np.exp(-beta * np.dot(color_difference, color_difference))
				graph.add_edge(node, int(node_ids[row + 1, column]), float(pairwise_weight), float(pairwise_weight))

	# Min-cut assigns source-side nodes to background and sink-side nodes to
	# foreground, producing the requested uint8 binary segmentation mask.
	graph.maxflow()
	refined_mask = np.zeros((height, width), dtype=np.uint8)
	for row in range(height):
		for column in range(width):
			if graph.get_segment(int(node_ids[row, column])) == 1:
				refined_mask[row, column] = 255

	return refined_mask, edge_map.astype(np.float32), lambda_map.astype(np.float32)

"""Fixed-lambda binary MRF refinement using PyMaxflow graph cuts."""

from __future__ import annotations

from typing import Any

import maxflow
import numpy as np


def _as_rgb_array(image: Any) -> np.ndarray:
	"""Convert an image-like object to an HxWx3 NumPy RGB array."""

	if hasattr(image, "convert"):
		image = image.convert("RGB")
	image_array = np.asarray(image)
	if image_array.ndim != 3 or image_array.shape[2] != 3:
		raise ValueError("image must have shape (height, width, 3)")
	return image_array.astype(np.float32, copy=False)


def refine_with_fixed_mrf(
	image: Any,
	foreground_probability: np.ndarray,
	lambda_value: float = 5.0,
	beta: float = 0.01,
) -> np.ndarray:
	"""Refine a CNN probability map with a fixed-lambda binary MRF.

	Parameters
	----------
	image:
		RGB image with shape ``(height, width, 3)``.
	foreground_probability:
		Pet probability map with shape ``(height, width)`` and values in [0, 1].
	lambda_value:
		Global multiplier for the contrast-sensitive Potts pairwise term.
	beta:
		Color-contrast sensitivity in ``exp(-beta * ||I_i - I_j||^2)``.

	Returns
	-------
	np.ndarray
		A ``uint8`` mask with background encoded as 0 and foreground as 255.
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
	if lambda_value < 0.0 or not np.isfinite(lambda_value):
		raise ValueError("lambda_value must be finite and non-negative")
	if beta < 0.0 or not np.isfinite(beta):
		raise ValueError("beta must be finite and non-negative")

	epsilon = 1e-10
	background_probability = 1.0 - foreground_probability

	# Unary costs are the negative log likelihood of assigning each label.
	background_cost = -np.log(background_probability + epsilon)
	foreground_cost = -np.log(foreground_probability + epsilon)

	graph = maxflow.GraphFloat()
	node_ids = graph.add_grid_nodes((height, width))

	for row in range(height):
		for column in range(width):
			node = int(node_ids[row, column])

			# Source side represents background (label 0); sink side is
			# foreground (label 1). With add_tedge(s->node, node->t), a
			# source assignment pays node->t, and a sink assignment pays s->node.
			# Swap the unary costs so source pays D(background) and sink pays
			# D(foreground): source capacity=D(foreground), sink capacity=D(background).
			graph.add_tedge(node, float(foreground_cost[row, column]), float(background_cost[row, column]))

			# Add right and down neighbors only: this creates every 4-connected
			# undirected pair once without constructing a dense pairwise matrix.
			if column + 1 < width:
				color_difference = image_array[row, column] - image_array[row, column + 1]
				pairwise_weight = lambda_value * np.exp(-beta * np.dot(color_difference, color_difference))
				graph.add_edge(node, int(node_ids[row, column + 1]), float(pairwise_weight), float(pairwise_weight))
			if row + 1 < height:
				color_difference = image_array[row, column] - image_array[row + 1, column]
				pairwise_weight = lambda_value * np.exp(-beta * np.dot(color_difference, color_difference))
				graph.add_edge(node, int(node_ids[row + 1, column]), float(pairwise_weight), float(pairwise_weight))

	# The min-cut assigns each node to source/background or sink/foreground.
	graph.maxflow()
	refined_mask = np.zeros((height, width), dtype=np.uint8)
	for row in range(height):
		for column in range(width):
			if graph.get_segment(int(node_ids[row, column])) == 1:
				refined_mask[row, column] = 255

	return refined_mask

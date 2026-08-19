# Adaptive Markov Random Field Refinement of Deep CNN Segmentation Maps Using Edge-Guided Smoothness Priors

Research scaffolding for studying edge-guided Markov Random Field (MRF) refinement of pretrained CNN segmentation maps.

## Project Pipeline

The intended research pipeline is:

1. Input image -> pretrained DeepLabV3 -> CNN class probabilities.
2. CNN probabilities -> unary potentials.
3. Input image -> Canny/Sobel edge detection -> edge map.
4. Edge map -> adaptive lambda map for spatially varying smoothness.
5. Unary and pairwise potentials -> graph cut / MRF refinement.
6. Evaluate and visualize the CNN, fixed-MRF, and adaptive-MRF outputs.

## Layout

- `data/raw/`: Original datasets and images.
- `data/processed/`: Preprocessed inputs, labels, and intermediate data.
- `outputs/cnn/`: Baseline CNN predictions.
- `outputs/fixed_mrf/`: Fixed-smoothness MRF predictions.
- `outputs/adaptive_mrf/`: Adaptive-MRF predictions.
- `outputs/figures/`: Research figures and visual comparisons.
- `src/`: Reusable research modules.
- `scripts/`: Experiment and evaluation entry points.

## Installation

Create and activate a virtual environment, then install dependencies:

```text
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Status

The current implementation includes the Oxford-IIIT Pet dataset loader, pretrained DeepLabV3 CNN baseline, fixed-lambda Potts MRF refinement, edge-guided adaptive-lambda MRF refinement, visualization utilities, an end-to-end comparison pipeline, and quantitative IoU and boundary F-score evaluation.

Generated datasets, model weights, masks, figures, and result files are intentionally excluded from version control. They can be reproduced with the scripts and `main.py`.

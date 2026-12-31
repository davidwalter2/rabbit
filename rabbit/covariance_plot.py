"""Draw the matrix used by rabbit_plot_cov on a caller-supplied axis."""

import numpy as np
import seaborn as sns


def draw_matrix(
    ax,
    matrix,
    *,
    correlation=False,
    ticklabels=None,
    cmap="coolwarm",
    annotate=False,
    **heatmap_options,
):
    if not isinstance(matrix, np.ndarray):
        matrix = matrix.values()
    half = matrix.ndim // 2
    if not half or matrix.shape[:half] != matrix.shape[half:]:
        raise ValueError(f"Expected a square covariance, got {matrix.shape}")
    if matrix.ndim > 2:
        flat = np.prod(matrix.shape[:half])
        matrix = matrix.reshape(flat, flat)
    if correlation:
        # Fixed parameters have undefined correlations. Mask their rows
        # and columns instead of dividing by zero.
        variance = np.diag(matrix)
        std_dev = np.sqrt(np.where(variance > 0, variance, np.nan))
        matrix = matrix / np.outer(std_dev, std_dev)
        heatmap_options.setdefault("vmin", -1)
        heatmap_options.setdefault("vmax", 1)
    if ticklabels is not None:
        heatmap_options.update(xticklabels=ticklabels, yticklabels=ticklabels)
    heatmap_options.setdefault("linewidths", 0.5)
    heatmap_options.setdefault("fmt", ".2g")
    heatmap_options.setdefault("square", True)
    heatmap_options.setdefault("cbar", True)
    return sns.heatmap(matrix, cmap=cmap, annot=annotate, ax=ax, **heatmap_options)

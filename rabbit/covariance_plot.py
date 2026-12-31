"""Draw the matrix used by rabbit_plot_cov on a caller-supplied axis."""

import numpy as np
import seaborn as sns


def draw_matrix(ax, matrix, *, correlation=False, ticklabels=None, cmap="coolwarm",
                annotate=False, **heatmap_options):
    if not isinstance(matrix, np.ndarray):
        matrix = matrix.values()
    if matrix.ndim > 2:
        flat = np.prod(matrix.shape[:matrix.ndim // 2])
        matrix = matrix.reshape(flat, flat)
    if correlation:
        std_dev = np.sqrt(np.diag(matrix))
        matrix = matrix / np.outer(std_dev, std_dev)
        heatmap_options.update(vmin=-1, vmax=1)
    if ticklabels is not None:
        heatmap_options.update(xticklabels=ticklabels, yticklabels=ticklabels)
    heatmap_options.setdefault("linewidths", 0.5)
    return sns.heatmap(matrix, cmap=cmap, annot=annotate, fmt=".2g", square=True,
                       cbar=True, ax=ax, **heatmap_options)

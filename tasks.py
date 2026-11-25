"""Visualization functions for Project 2 (Iris classifier visualization).

Keep plotting separate from model fitting: every public function receives
pre-computed grids, probabilities, or already-fitted models from the caller.
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

# Shared visual constants (Okabe-Ito inspired, colorblind-friendly palette)
SPECIES_NAMES = ("setosa", "versicolor", "virginica")
REGION_COLORS = ("#CFE2F7", "#F8DEC5", "#CBE9E1")
POINT_COLORS = ("#1E64C8", "#C85A17", "#0F8B6D")
POINT_MARKERS = ("o", "s", "^")
BOUNDARY_INK = "#2B2D42"

_REGION_CMAP = ListedColormap(REGION_COLORS)
_REGION_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], _REGION_CMAP.N)


def _validate_2d_grid(xx: np.ndarray, yy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate 2D coordinate meshgrid arrays and return them as float arrays."""
    xx_arr = np.asarray(xx, dtype=float)
    yy_arr = np.asarray(yy, dtype=float)
    if xx_arr.ndim != 2 or xx_arr.shape != yy_arr.shape:
        raise ValueError(
            f"xx and yy must be 2D arrays with identical shapes, got {xx_arr.shape} and {yy_arr.shape}."
        )
    return xx_arr, yy_arr


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """Draw predicted 2D class decision regions overlaid with observed Iris flowers."""
    xx_arr, yy_arr = _validate_2d_grid(xx, yy)
    region_arr = np.asarray(region)
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=int)

    if region_arr.shape != xx_arr.shape:
        raise ValueError(f"region shape {region_arr.shape} must match grid shape {xx_arr.shape}.")
    if X_arr.ndim != 2 or X_arr.shape[1] != 2:
        raise ValueError(f"X must have shape (N, 2), got {X_arr.shape}.")
    if y_arr.shape != (X_arr.shape[0],):
        raise ValueError(f"y shape {y_arr.shape} must match number of samples ({X_arr.shape[0]},).")

    # Background predicted regions + crisp class-transition boundary contours
    ax.contourf(
        xx_arr,
        yy_arr,
        region_arr,
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=_REGION_CMAP,
        norm=_REGION_NORM,
        alpha=0.88,
        zorder=1,
    )
    ax.contour(
        xx_arr,
        yy_arr,
        region_arr,
        levels=[0.5, 1.5],
        colors=BOUNDARY_INK,
        linewidths=1.0,
        alpha=0.85,
        zorder=2,
    )

    # Overlay measured flowers grouped by true species for clean legend and readability
    for cls_id, name in enumerate(SPECIES_NAMES):
        mask = y_arr == cls_id
        if np.any(mask):
            ax.scatter(
                X_arr[mask, 0],
                X_arr[mask, 1],
                c=POINT_COLORS[cls_id],
                marker=POINT_MARKERS[cls_id],
                s=30,
                edgecolors="white",
                linewidths=0.55,
                label=name,
                zorder=3,
            )

    ax.set_xlim(float(xx_arr.min()), float(xx_arr.max()))
    ax.set_ylim(float(yy_arr.min()), float(yy_arr.max()))
    ax.set_xlabel("Petal length $x_3$ (cm)")
    ax.set_ylabel("Petal width $x_4$ (cm)")
    ax.set_title("Predicted decision regions and observed species")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(title="Observed species", loc="upper left", frameon=True, framealpha=0.92, fontsize=9)
    return ax


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw one 2D probability panel per species with a shared 0–1 color scale."""
    xx_arr, yy_arr = _validate_2d_grid(xx, yy)
    probs = np.asarray(probabilities, dtype=float)
    axes_list = list(np.ravel(axes))
    names = [str(name) for name in class_names]

    if probs.ndim != 3 or probs.shape[:2] != xx_arr.shape:
        raise ValueError(
            f"probabilities must have shape {(*xx_arr.shape, 'C')}, got {probs.shape}."
        )
    n_classes = probs.shape[2]
    if len(axes_list) != n_classes or len(names) != n_classes:
        raise ValueError(
            f"Expected {n_classes} axes and class_names, got {len(axes_list)} and {len(names)}."
        )

    levels = np.linspace(0.0, 1.0, 11)
    ticks = [0.0, 0.25, 0.5, 0.75, 1.0]

    for k, (ax, name) in enumerate(zip(axes_list, names)):
        prob_k = np.clip(probs[..., k], 0.0, 1.0)
        cf = ax.contourf(
            xx_arr,
            yy_arr,
            prob_k,
            levels=levels,
            vmin=0.0,
            vmax=1.0,
            cmap="viridis",
        )
        # Highlight the P = 0.5 isoline when present in this panel
        if float(prob_k.min()) < 0.5 < float(prob_k.max()):
            ax.contour(
                xx_arr,
                yy_arr,
                prob_k,
                levels=[0.5],
                colors="white",
                linewidths=1.0,
                linestyles="--",
                alpha=0.88,
            )

        ax.set_xlim(float(xx_arr.min()), float(xx_arr.max()))
        ax.set_ylim(float(yy_arr.min()), float(yy_arr.max()))
        ax.set_xlabel("Petal length $x_3$ (cm)")
        ax.set_ylabel("Petal width $x_4$ (cm)")
        ax.set_title(f"$P(\\mathrm{{{name}}})$")
        cbar = ax.figure.colorbar(cf, ax=ax, ticks=ticks, pad=0.02, shrink=0.92)
        cbar.set_label("Predicted probability", fontsize=9)
        cbar.ax.tick_params(labelsize=8)

    return axes_list


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    raise NotImplementedError("TODO C: 3D decision boundary")


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    raise NotImplementedError("TODO D: 3D probability view")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")

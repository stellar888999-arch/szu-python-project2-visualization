"""Visualization functions for Project 2 (Iris classifier visualization).

Keep plotting separate from model fitting: every public function receives
pre-computed grids, probabilities, or already-fitted models from the caller.
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

# Shared visual constants (Okabe-Ito inspired, colorblind-friendly palette)
SPECIES_NAMES = ("setosa", "versicolor", "virginica")
REGION_COLORS = ("#CFE2F7", "#F8DEC5", "#CBE9E1")
POINT_COLORS = ("#1E64C8", "#C85A17", "#0F8B6D")
POINT_MARKERS = ("o", "s", "^")
BOUNDARY_INK = "#2B2D42"
PLANE_COLOR = "#6C757D"
VIEW_3D_ELEV = 20
VIEW_3D_AZIM = -58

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

    # Annotate validation case #133 (5.1, 1.5; true virginica) on the standard Iris dataset
    # so readers can directly inspect which side of each classifier's boundary it falls on.
    if len(X_arr) == 150 and np.allclose(X_arr[133], [5.1, 1.5], atol=1e-6) and int(y_arr[133]) == 2:
        p133 = X_arr[133]
        dist2 = (xx_arr - p133[0]) ** 2 + (yy_arr - p133[1]) ** 2
        pred_133 = int(region_arr.ravel()[int(np.argmin(dist2))])
        pred_label = SPECIES_NAMES[pred_133] if 0 <= pred_133 < len(SPECIES_NAMES) else str(pred_133)
        ax.scatter(
            [p133[0]],
            [p133[1]],
            facecolors="none",
            edgecolors="#D62828",
            s=120,
            linewidths=1.7,
            zorder=4,
            label="val case #133",
        )
        ax.annotate(
            f"#133 (5.1, 1.5)\ntrue: virginica\npred: {pred_label}",
            xy=(p133[0], p133[1]),
            xytext=(5.38, 0.68),
            fontsize=9.5,
            color="#2B2D42",
            bbox={"boxstyle": "round,pad=0.30", "fc": "white", "ec": "#D62828", "lw": 1.0, "alpha": 0.95},
            arrowprops={"arrowstyle": "->", "color": "#D62828", "lw": 1.4, "shrinkA": 0, "shrinkB": 5},
            zorder=5,
        )

    ax.set_xlim(float(xx_arr.min()), float(xx_arr.max()))
    ax.set_ylim(float(yy_arr.min()), float(yy_arr.max()))
    ax.set_xlabel("Petal length $x_3$ (cm)", fontsize=11)
    ax.set_ylabel("Petal width $x_4$ (cm)", fontsize=11)
    ax.set_title("Predicted decision regions and observed species", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(title="Observed species", title_fontsize=10, loc="upper left", frameon=True, framealpha=0.92, fontsize=9.5)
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
        ax.set_xlabel("Petal length $x_3$ (cm)", fontsize=10.5)
        ax.set_ylabel("Petal width $x_4$ (cm)", fontsize=10.5)
        ax.set_title(f"$P(\\mathrm{{{name}}})$", fontsize=12)
        ax.tick_params(labelsize=9.5)
        cbar = ax.figure.colorbar(cf, ax=ax, ticks=ticks, pad=0.02, shrink=0.92)
        cbar.set_label("Predicted probability", fontsize=10)
        cbar.ax.tick_params(labelsize=9)

    return axes_list


def _validate_binary_3d(model, X, y) -> tuple[np.ndarray, np.ndarray, int]:
    """Validate 3D binary inputs and locate the virginica (class 2) probability column."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    if X_arr.ndim != 2 or X_arr.shape[1] != 3:
        raise ValueError(f"X must have shape (N, 3), got {X_arr.shape}.")
    if y_arr.shape != (X_arr.shape[0],):
        raise ValueError(f"y shape {y_arr.shape} must match number of samples ({X_arr.shape[0]},).")
    classes = np.asarray(model.classes_)
    if len(classes) != 2:
        raise ValueError(f"Expected a binary classifier, got classes_={classes}.")
    matches = np.where(classes == 2)[0]
    virginica_idx = int(matches[0]) if len(matches) else 1
    return X_arr, y_arr, virginica_idx


def _compute_3d_bounds(X_arr: np.ndarray) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return consistent padded 3D axis bounds for (x2, x3, x4) in centimeters."""
    pads = (0.12, 0.25, 0.14)
    mins = X_arr.min(axis=0)
    maxs = X_arr.max(axis=0)
    return tuple((float(lo - pad), float(hi + pad)) for lo, hi, pad in zip(mins, maxs, pads))


def _build_clipped_plane_grid(
    model,
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    n_u: int = 25,
    n_v: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a smooth parametric mesh for w2*x2 + w3*x3 + w4*x4 + b = 0 clipped to bounds.

    Solves along the axis with the largest |w_k| so near-vertical planes (e.g. w4 ~= 0)
    remain numerically stable and stay strictly inside the 3D bounding box.
    """
    w = np.asarray(model.coef_[0], dtype=float)
    if w.shape != (3,):
        raise ValueError(f"Expected 3 linear coefficients, got shape {w.shape}.")
    b = float(model.intercept_[0])

    # Order axes by |w|: smallest -> u_ax, middle -> v_ax, largest -> solve_ax
    u_ax, v_ax, solve_ax = [int(i) for i in np.argsort(np.abs(w))]
    w_u, w_v, w_s = float(w[u_ax]), float(w[v_ax]), float(w[solve_ax])
    if abs(w_s) < 1e-12:
        raise ValueError("Linear decision plane has near-zero normal vector (max |w| < 1e-12).")

    u_lo, u_hi = bounds[u_ax]
    v_lo, v_hi = bounds[v_ax]
    s_lo, s_hi = bounds[solve_ax]

    u_vals = np.linspace(u_lo, u_hi, n_u)
    grids = [np.full((n_u, n_v), np.nan, dtype=float) for _ in range(3)]

    for i, u_val in enumerate(u_vals):
        if abs(w_v) > 1e-12:
            v_a = -(w_u * u_val + w_s * s_lo + b) / w_v
            v_b = -(w_u * u_val + w_s * s_hi + b) / w_v
            seg_lo = max(v_lo, min(v_a, v_b))
            seg_hi = min(v_hi, max(v_a, v_b))
        else:
            s_const = -(w_u * u_val + b) / w_s
            if s_lo <= s_const <= s_hi:
                seg_lo, seg_hi = v_lo, v_hi
            else:
                seg_lo, seg_hi = 1.0, -1.0

        if seg_lo <= seg_hi:
            v_row = np.linspace(seg_lo, seg_hi, n_v)
            s_row = -(w_u * u_val + w_v * v_row + b) / w_s
            grids[u_ax][i, :] = u_val
            grids[v_ax][i, :] = v_row
            grids[solve_ax][i, :] = s_row

    return grids[0], grids[1], grids[2]


def _style_3d_axes(
    ax,
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    title: str,
) -> None:
    """Apply consistent 3D axis limits, clean ticks, units, camera angle, and pane styling."""
    (x2_lo, x2_hi), (x3_lo, x3_hi), (x4_lo, x4_hi) = bounds
    ax.set_xlim(x2_lo, x2_hi)
    ax.set_ylim(x3_lo, x3_hi)
    ax.set_zlim(x4_lo, x4_hi)
    ax.set_xticks([2.0, 2.5, 3.0, 3.5])
    ax.set_yticks([3.0, 4.0, 5.0, 6.0, 7.0])
    ax.set_zticks([1.0, 1.4, 1.8, 2.2, 2.6])
    ax.set_xlabel("Sepal width $x_2$ (cm)", labelpad=9, fontsize=11)
    ax.set_ylabel("Petal length $x_3$ (cm)", labelpad=9, fontsize=11)
    ax.set_zlabel("Petal width $x_4$ (cm)", labelpad=10, fontsize=11)
    ax.tick_params(labelsize=9.5)
    ax.set_title(title, pad=10, fontsize=12)
    ax.view_init(elev=VIEW_3D_ELEV, azim=VIEW_3D_AZIM)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    """Draw observed versicolor/virginica flowers and the linear P(virginica)=0.5 plane in 3D."""
    X_arr, y_arr, _ = _validate_binary_3d(model, X, y)
    bounds = _compute_3d_bounds(X_arr)
    x2_grid, x3_grid, x4_grid = _build_clipped_plane_grid(model, bounds)

    # Render the exact clipped decision plane s = w2*x2 + w3*x3 + w4*x4 + b = 0
    ax.plot_surface(
        x2_grid,
        x3_grid,
        x4_grid,
        color=PLANE_COLOR,
        alpha=0.34,
        edgecolor="#495057",
        linewidth=0.25,
        rstride=4,
        cstride=4,
        shade=True,
    )

    # Overlay measured versicolor (1) and virginica (2) flowers
    handles = []
    for cls_id, name in ((1, "versicolor"), (2, "virginica")):
        mask = y_arr == cls_id
        if np.any(mask):
            sc = ax.scatter(
                X_arr[mask, 0],
                X_arr[mask, 1],
                X_arr[mask, 2],
                c=POINT_COLORS[cls_id],
                marker=POINT_MARKERS[cls_id],
                s=36,
                edgecolors="white",
                linewidths=0.5,
                alpha=0.92,
                depthshade=True,
                label=f"{name} (observed)",
            )
            handles.append(sc)

    handles.append(
        Patch(
            facecolor=PLANE_COLOR,
            edgecolor="#495057",
            alpha=0.45,
            label="$P(\\mathrm{virginica}) = 0.5$ plane",
        )
    )

    _style_3d_axes(ax, bounds, "3D binary logistic decision plane ($P(\\mathrm{virginica}) = 0.5$)")
    ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.92, fontsize=10)
    return ax


def _sample_3d_probe_grid(
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    counts: tuple[int, int, int] = (11, 15, 11),
) -> np.ndarray:
    """Create a regular 3D probe grid of shape (n2*n3*n4, 3) across (x2, x3, x4)."""
    (x2_lo, x2_hi), (x3_lo, x3_hi), (x4_lo, x4_hi) = bounds
    g2, g3, g4 = np.meshgrid(
        np.linspace(x2_lo, x2_hi, counts[0]),
        np.linspace(x3_lo, x3_hi, counts[1]),
        np.linspace(x4_lo, x4_hi, counts[2]),
        indexing="ij",
    )
    return np.c_[g2.ravel(), g3.ravel(), g4.ravel()]


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """Draw a 3D probe grid colored by P(virginica) overlaid with observed flowers."""
    X_arr, y_arr, virginica_idx = _validate_binary_3d(model, X, y)
    bounds = _compute_3d_bounds(X_arr)
    probes = _sample_3d_probe_grid(bounds, counts=(11, 15, 11))
    p_virginica = np.clip(model.predict_proba(probes)[:, virginica_idx], 0.0, 1.0)

    # 3D probability volume probes with fixed 0–1 color scale (depthshade off for faithful colors)
    probe_sc = ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=p_virginica,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=15,
        marker="s",
        alpha=0.22,
        linewidths=0.0,
        depthshade=False,
    )

    # Overlay measured flowers with dark outlines so observed labels remain distinct
    for cls_id, name in ((1, "versicolor"), (2, "virginica")):
        mask = y_arr == cls_id
        if np.any(mask):
            ax.scatter(
                X_arr[mask, 0],
                X_arr[mask, 1],
                X_arr[mask, 2],
                c=POINT_COLORS[cls_id],
                marker=POINT_MARKERS[cls_id],
                s=38,
                edgecolors="#1B1B1B",
                linewidths=0.65,
                alpha=0.96,
                depthshade=False,
                label=f"{name} (observed)",
            )

    _style_3d_axes(ax, bounds, "$P(\\mathrm{virginica})$ across the 3D probe grid")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=10)
    cbar = ax.figure.colorbar(
        probe_sc,
        ax=ax,
        ticks=[0.0, 0.25, 0.5, 0.75, 1.0],
        shrink=0.72,
        pad=0.14,
    )
    cbar.set_label("$P(\\mathrm{virginica})$ at probe", fontsize=11)
    cbar.ax.tick_params(labelsize=9.5)
    cbar.mappable.set_clim(0.0, 1.0)
    cbar.solids.set_alpha(0.95)
    return ax


def plot_boundary_probability_overlay_3d(ax, model, X, y):
    """Task 4 extension: overlay the P(virginica)=0.5 plane, 3D probability probes, and misclassified points."""
    X_arr, y_arr, virginica_idx = _validate_binary_3d(model, X, y)
    bounds = _compute_3d_bounds(X_arr)
    x2_grid, x3_grid, x4_grid = _build_clipped_plane_grid(model, bounds)
    probes = _sample_3d_probe_grid(bounds, counts=(11, 15, 11))
    p_virginica = np.clip(model.predict_proba(probes)[:, virginica_idx], 0.0, 1.0)

    # 3D probability probes (slightly higher alpha near the uncertain band 0.25..0.75)
    probe_sc = ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=p_virginica,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=14,
        marker="s",
        alpha=0.20,
        linewidths=0.0,
        depthshade=False,
    )

    # Overlay the linear 0.5 boundary plane
    ax.plot_surface(
        x2_grid,
        x3_grid,
        x4_grid,
        color=PLANE_COLOR,
        alpha=0.36,
        edgecolor="#343A40",
        linewidth=0.25,
        rstride=4,
        cstride=4,
        shade=True,
    )

    handles = []
    for cls_id, name in ((1, "versicolor"), (2, "virginica")):
        mask = y_arr == cls_id
        if np.any(mask):
            sc = ax.scatter(
                X_arr[mask, 0],
                X_arr[mask, 1],
                X_arr[mask, 2],
                c=POINT_COLORS[cls_id],
                marker=POINT_MARKERS[cls_id],
                s=36,
                edgecolors="#1B1B1B",
                linewidths=0.6,
                alpha=0.96,
                depthshade=False,
                label=f"{name} (observed)",
            )
            handles.append(sc)

    # Highlight the 3 flowers misclassified by the 3D linear plane
    preds = model.predict(X_arr)
    wrong = preds != y_arr
    if np.any(wrong):
        err_sc = ax.scatter(
            X_arr[wrong, 0],
            X_arr[wrong, 1],
            X_arr[wrong, 2],
            facecolors="none",
            edgecolors="#D62828",
            s=145,
            linewidths=1.8,
            depthshade=False,
            label=f"3D fit error ({int(wrong.sum())}/100)",
        )
        handles.append(err_sc)

    handles.append(
        Patch(
            facecolor=PLANE_COLOR,
            edgecolor="#343A40",
            alpha=0.45,
            label="$P(\\mathrm{virginica}) = 0.5$ plane",
        )
    )

    _style_3d_axes(ax, bounds, "3D overlay: decision plane, probes & fit errors")
    ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.92, fontsize=9.5)
    return probe_sc


def plot_probability_slices_2d(axes, model, X, y, x2_values=(2.4, 3.0, 3.6), band=0.25):
    """Task 4 extension: 2D (x3, x4) probability slices at fixed sepal widths x2."""
    X_arr, y_arr, virginica_idx = _validate_binary_3d(model, X, y)
    _, (x3_lo, x3_hi), (x4_lo, x4_hi) = _compute_3d_bounds(X_arr)
    g3, g4 = np.meshgrid(np.linspace(x3_lo, x3_hi, 140), np.linspace(x4_lo, x4_hi, 120))
    levels = np.linspace(0.0, 1.0, 11)
    axes_list = list(np.ravel(axes))
    last_cf = None

    for ax, x2_fixed in zip(axes_list, x2_values):
        probes = np.c_[np.full(g3.size, float(x2_fixed)), g3.ravel(), g4.ravel()]
        p_grid = np.clip(model.predict_proba(probes)[:, virginica_idx], 0.0, 1.0).reshape(g3.shape)
        last_cf = ax.contourf(g3, g4, p_grid, levels=levels, vmin=0.0, vmax=1.0, cmap="viridis")

        # Draw P=0.5 (solid white) and P=0.25 / 0.75 (dashed white) isolines
        ax.contour(g3, g4, p_grid, levels=[0.5], colors="white", linewidths=1.5, linestyles="-")
        ax.contour(
            g3,
            g4,
            p_grid,
            levels=[0.25, 0.75],
            colors="white",
            linewidths=0.9,
            linestyles="--",
            alpha=0.8,
        )

        # Plot observed flowers whose sepal width falls near this slice
        near = np.abs(X_arr[:, 0] - float(x2_fixed)) <= band
        for cls_id, name in ((1, "versicolor"), (2, "virginica")):
            mask = near & (y_arr == cls_id)
            if np.any(mask):
                ax.scatter(
                    X_arr[mask, 1],
                    X_arr[mask, 2],
                    c=POINT_COLORS[cls_id],
                    marker=POINT_MARKERS[cls_id],
                    s=30,
                    edgecolors="white",
                    linewidths=0.6,
                    zorder=3,
                    label=name,
                )

        # Show exact solved x4 at x3=5.0 cm on the slice to quantify the x2 tilt
        w2, w3, w4 = np.asarray(model.coef_[0], dtype=float)
        b = float(model.intercept_[0])
        x4_at_5 = -(w2 * float(x2_fixed) + w3 * 5.0 + b) / w4
        ax.set_title(
            f"Slice $x_2 = {x2_fixed:.1f}$ cm  ($x_4|_{{x_3=5}} = {x4_at_5:.2f}$ cm, $n={int(near.sum())}$)",
            fontsize=11,
        )
        ax.set_xlim(x3_lo, x3_hi)
        ax.set_ylim(x4_lo, x4_hi)
        ax.set_xlabel("Petal length $x_3$ (cm)", fontsize=10.5)
        ax.set_ylabel("Petal width $x_4$ (cm)", fontsize=10.5)
        ax.tick_params(labelsize=9.5)

    return last_cf


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    """Render one saved linear classifier state (W, b) on the 2D petal grid without retraining.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes (cleared before drawing so the function works for both snapshots and animations).
    state : tuple[np.ndarray, np.ndarray] | dict
        Either ``(W, b)`` with shapes ``(2, 3)`` and ``(3,)`` or a dict containing keys
        ``W``/``weights``, ``b``/``biases``, and optional metadata ``scaler``, ``epoch``,
        ``train_acc``, ``val_acc``, ``show_legend``, ``val_mask``.
    grid : np.ndarray
        Raw petal coordinate probes of shape ``(H * W, 2)`` matching ``shape``.
    shape : tuple[int, int]
        Target 2D grid shape ``(n_rows, n_cols)``.
    X, y : np.ndarray
        Observed petal measurements ``(N, 2)`` in cm and integer species labels ``(N,)``.
    """
    if isinstance(state, dict):
        W = np.asarray(state.get("W", state.get("weights")), dtype=float)
        b = np.asarray(state.get("b", state.get("biases")), dtype=float)
        scaler = state.get("scaler")
        epoch = state.get("epoch")
        train_acc = state.get("train_acc")
        val_acc = state.get("val_acc")
        show_legend = bool(state.get("show_legend", False))
        val_mask = state.get("val_mask")
    else:
        W, b = state
        W = np.asarray(W, dtype=float)
        b = np.asarray(b, dtype=float)
        scaler = None
        epoch = None
        train_acc = None
        val_acc = None
        show_legend = False
        val_mask = None

    if W.shape != (2, 3) or b.shape != (3,):
        raise ValueError(f"Expected W shape (2, 3) and b shape (3,), got {W.shape} and {b.shape}.")

    grid_arr = np.asarray(grid, dtype=float)
    if grid_arr.ndim != 2 or grid_arr.shape[1] != 2 or grid_arr.shape[0] != int(np.prod(shape)):
        raise ValueError(f"grid shape {grid_arr.shape} is incompatible with shape {shape}.")

    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=int)

    probe_features = scaler.transform(grid_arr) if scaler is not None else grid_arr
    region = (probe_features @ W + b).argmax(axis=1).reshape(shape)
    xx = grid_arr[:, 0].reshape(shape)
    yy = grid_arr[:, 1].reshape(shape)

    ax.clear()
    ax.contourf(
        xx,
        yy,
        region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=_REGION_CMAP,
        norm=_REGION_NORM,
        alpha=0.88,
        zorder=1,
    )
    ax.contour(
        xx,
        yy,
        region,
        levels=[0.5, 1.5],
        colors=BOUNDARY_INK,
        linewidths=1.0,
        alpha=0.85,
        zorder=2,
    )

    for cls_id, name in enumerate(SPECIES_NAMES):
        mask = y_arr == cls_id
        if np.any(mask):
            ax.scatter(
                X_arr[mask, 0],
                X_arr[mask, 1],
                c=POINT_COLORS[cls_id],
                marker=POINT_MARKERS[cls_id],
                s=22,
                edgecolors="white",
                linewidths=0.45,
                label=name,
                zorder=3,
            )

    # Optionally circle misclassified validation flowers at this saved state
    if val_mask is not None and scaler is not None:
        val_idx = np.asarray(val_mask)
        val_pred = (scaler.transform(X_arr[val_idx]) @ W + b).argmax(axis=1)
        wrong = val_idx[val_pred != y_arr[val_idx]]
        if len(wrong):
            ax.scatter(
                X_arr[wrong, 0],
                X_arr[wrong, 1],
                facecolors="none",
                edgecolors="#D62828",
                s=88,
                linewidths=1.4,
                label="Val error",
                zorder=4,
            )

    ax.set_xlim(float(xx.min()), float(xx.max()))
    ax.set_ylim(float(yy.min()), float(yy.max()))
    ax.set_xlabel("Petal length $x_3$ (cm)", fontsize=10.5)
    ax.set_ylabel("Petal width $x_4$ (cm)", fontsize=10.5)
    ax.tick_params(labelsize=9.5)
    if epoch is not None and train_acc is not None and val_acc is not None:
        ax.set_title(
            f"Epoch {int(epoch)} (Tr {train_acc * 100:.1f}%, Val {val_acc * 100:.1f}%)",
            fontsize=10.8,
        )
    elif epoch is not None:
        ax.set_title(f"Epoch {int(epoch)}", fontsize=11)
    else:
        ax.set_title("Saved linear classifier state", fontsize=11)

    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.32, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if show_legend:
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=9)
    return ax

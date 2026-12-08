"""Generate Task #4 extension outputs and machine-verified experiment metrics.

Extensions implemented:
1. Saved-state learning replay (`outputs/ext_learning_replay.png` and
   `outputs/ext_learning_replay.gif`): replays saved `(W, b)` checkpoints from
   `data/learning_states.npz` via `tasks.draw_frame` alongside the accuracy
   trajectory in `data/learning_history.csv`, highlighting why validation
   accuracy peaks at 95.6% (epochs 125–171) before shifting to 91.1% at epoch 300.
2. 3D decision-plane & probability overlay with 2D fixed-sepal-width slices
   (`outputs/ext_3d_overlay_and_slices.png`): combines Task #2 and Task #3 and
   quantifies how sepal width x2 weakly tilts the P(virginica)=0.5 boundary.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tasks import (
    draw_frame,
    plot_boundary_probability_overlay_3d,
    plot_probability_slices_2d,
)


def load_history(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read learning_history.csv without requiring pandas."""
    epochs, train_acc, val_acc = [], [], []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(round(float(row["epoch"]))))
            train_acc.append(float(row["train_accuracy"]))
            val_acc.append(float(row["val_accuracy"]))
    return np.array(epochs, dtype=int), np.array(train_acc, dtype=float), np.array(val_acc, dtype=float)


def build_learning_replay_figure(
    out_path: Path,
    weights: np.ndarray,
    biases: np.ndarray,
    epochs: np.ndarray,
    train_acc: np.ndarray,
    val_acc: np.ndarray,
    scaler: StandardScaler,
    grid: np.ndarray,
    grid_shape: tuple[int, int],
    X: np.ndarray,
    y: np.ndarray,
    val_idx: np.ndarray,
    key_epochs: tuple[int, ...] = (0, 15, 130, 300),
) -> None:
    """Create the multi-panel learning replay summary figure."""
    fig = plt.figure(figsize=(13.5, 6.8), layout="constrained")
    gs = fig.add_gridspec(2, len(key_epochs), height_ratios=[1.15, 0.95], hspace=0.14)

    for col, ep in enumerate(key_epochs):
        ax = fig.add_subplot(gs[0, col])
        state = {
            "W": weights[ep],
            "b": biases[ep],
            "scaler": scaler,
            "epoch": ep,
            "train_acc": train_acc[ep],
            "val_acc": val_acc[ep],
            "show_legend": col == 0,
            "val_mask": val_idx,
        }
        draw_frame(ax, state, grid, grid_shape, X, y)
        if col > 0:
            ax.set_ylabel("")

    # Bottom panel: synchronized training & validation accuracy curves
    ax_curve = fig.add_subplot(gs[1, :])
    ax_curve.plot(epochs, train_acc * 100.0, color="#1E64C8", linewidth=2.0, label="Training accuracy (n = 105)")
    ax_curve.plot(
        epochs,
        val_acc * 100.0,
        color="#C85A17",
        linewidth=2.0,
        linestyle="--",
        label="Validation accuracy (n = 45)",
    )

    peak_val = float(val_acc.max())
    peak_mask = np.isclose(val_acc, peak_val)
    peak_start, peak_end = int(epochs[peak_mask][0]), int(epochs[peak_mask][-1])
    ax_curve.axvspan(
        peak_start,
        peak_end,
        color="#CBE9E1",
        alpha=0.45,
        label=f"Validation peak plateau: {peak_val * 100:.1f}% (epochs {peak_start}–{peak_end})",
    )

    for ep in key_epochs:
        ax_curve.axvline(ep, color="#495057", linestyle=":", linewidth=1.0, alpha=0.75)
        ax_curve.scatter([ep], [val_acc[ep] * 100.0], color="#D62828", s=40, zorder=5)
        offset_y = -11 if ep in (130, 300) else 6
        offset_x = -26 if ep == 300 else 4
        ax_curve.annotate(
            f"Ep {ep}: {val_acc[ep] * 100:.1f}%",
            xy=(ep, val_acc[ep] * 100.0),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            fontsize=10,
            color="#2B2D42",
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#ADB5BD", "alpha": 0.92},
        )

    ax_curve.set_xlim(-3, int(epochs[-1]) + 5)
    ax_curve.set_ylim(20, 104)
    ax_curve.set_xlabel("Epoch (saved checkpoint index)", fontsize=11)
    ax_curve.set_ylabel("Classification accuracy (%)", fontsize=11)
    ax_curve.set_title("Saved-state learning trajectory: boundary evolution and late-epoch validation drift", fontsize=12)
    ax_curve.tick_params(labelsize=10)
    ax_curve.grid(True, linestyle=":", linewidth=0.6, alpha=0.45)
    ax_curve.spines["top"].set_visible(False)
    ax_curve.spines["right"].set_visible(False)
    ax_curve.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=10)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def build_learning_replay_gif(
    out_path: Path,
    weights: np.ndarray,
    biases: np.ndarray,
    epochs: np.ndarray,
    train_acc: np.ndarray,
    val_acc: np.ndarray,
    scaler: StandardScaler,
    grid: np.ndarray,
    grid_shape: tuple[int, int],
    X: np.ndarray,
    y: np.ndarray,
    val_idx: np.ndarray,
) -> int:
    """Render an animated GIF replaying saved (W, b) states without retraining."""
    sampled_epochs = [
        0, 1, 2, 3, 5, 8, 12, 15, 20, 28, 36, 45, 55, 65, 75, 85, 95,
        105, 115, 125, 130, 140, 150, 165, 180, 200, 220, 240, 260, 280, 290, 300,
    ]
    frames: list[Image.Image] = []
    fig, (ax_map, ax_acc) = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]}, layout="constrained")

    for ep in sampled_epochs:
        state = {
            "W": weights[ep],
            "b": biases[ep],
            "scaler": scaler,
            "epoch": ep,
            "train_acc": train_acc[ep],
            "val_acc": val_acc[ep],
            "show_legend": True,
            "val_mask": val_idx,
        }
        draw_frame(ax_map, state, grid, grid_shape, X, y)

        ax_acc.clear()
        ax_acc.plot(epochs, train_acc * 100.0, color="#1E64C8", alpha=0.25, linewidth=1.5)
        ax_acc.plot(epochs, val_acc * 100.0, color="#C85A17", alpha=0.25, linewidth=1.5, linestyle="--")
        ax_acc.plot(epochs[: ep + 1], train_acc[: ep + 1] * 100.0, color="#1E64C8", linewidth=2.2, label="Train")
        ax_acc.plot(epochs[: ep + 1], val_acc[: ep + 1] * 100.0, color="#C85A17", linewidth=2.2, linestyle="--", label="Val")
        ax_acc.scatter([ep], [train_acc[ep] * 100.0], color="#1E64C8", s=35, zorder=5)
        ax_acc.scatter([ep], [val_acc[ep] * 100.0], color="#C85A17", s=35, zorder=5)
        ax_acc.set_xlim(-3, 305)
        ax_acc.set_ylim(20, 104)
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.set_title(f"Accuracy up to epoch {ep}", fontsize=10)
        ax_acc.grid(True, linestyle=":", alpha=0.4)
        ax_acc.spines["top"].set_visible(False)
        ax_acc.spines["right"].set_visible(False)
        ax_acc.legend(loc="lower right", fontsize=8.5)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
        buf.close()

    plt.close(fig)
    durations = [240] * (len(frames) - 1) + [1400]
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return len(frames)


def build_3d_overlay_and_slices_figure(out_path: Path, model3, X3: np.ndarray, y3: np.ndarray) -> None:
    """Create combined 3D overlay + three 2D fixed-sepal-width probability slices."""
    fig = plt.figure(figsize=(14.0, 5.8))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1.0], wspace=0.22, hspace=0.52, left=0.04, right=0.91, top=0.92, bottom=0.09)

    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    plot_boundary_probability_overlay_3d(ax3d, model3, X3, y3)

    slice_axes = [fig.add_subplot(gs[row, 1]) for row in range(3)]
    last_cf = plot_probability_slices_2d(slice_axes, model3, X3, y3, x2_values=(2.4, 3.0, 3.6), band=0.25)
    for ax in slice_axes[:-1]:
        ax.set_xlabel("")

    cbar_ax = fig.add_axes([0.925, 0.14, 0.016, 0.72])
    cbar = fig.colorbar(last_cf, cax=cbar_ax, ticks=[0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_label("$P(\\mathrm{virginica})$ (shared 0–1 scale)", fontsize=11)
    cbar.ax.tick_params(labelsize=9.5)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def collect_metrics(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    scaler: StandardScaler,
    iris_names: list[str],
    model3,
    X3: np.ndarray,
    y3: np.ndarray,
    mask3: np.ndarray,
    weights: np.ndarray,
    biases: np.ndarray,
    epochs: np.ndarray,
    train_acc: np.ndarray,
    val_acc: np.ndarray,
) -> dict:
    """Compute and verify all quantitative metrics reported in README and the experiment report."""
    models_summary = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, factory in [
        ("logistic", lambda: LogisticRegression(max_iter=500)),
        ("forest", lambda: RandomForestClassifier(n_estimators=100, random_state=42)),
    ]:
        model = factory()
        model.fit(scaler.transform(X[train_idx]), y[train_idx])
        tr_pred = model.predict(scaler.transform(X[train_idx]))
        va_pred = model.predict(scaler.transform(X[val_idx]))
        va_prob = model.predict_proba(scaler.transform(X[val_idx]))
        cv_scores = cross_val_score(make_pipeline(StandardScaler(), factory()), X, y, cv=cv)
        val_errors = []
        for pos in np.where(va_pred != y[val_idx])[0]:
            sample_id = int(val_idx[pos])
            val_errors.append(
                {
                    "iris_index": sample_id,
                    "petal_length_cm": float(X[sample_id, 0]),
                    "petal_width_cm": float(X[sample_id, 1]),
                    "true_species": iris_names[int(y[sample_id])],
                    "pred_species": iris_names[int(va_pred[pos])],
                    "probabilities": [round(float(v), 4) for v in va_prob[pos]],
                }
            )
        probe_a = model.predict_proba(scaler.transform([[5.0, 1.2]]))[0]
        y_val_oh = np.eye(len(iris_names))[y[val_idx]]
        brier_val = float(np.mean(np.sum((va_prob - y_val_oh) ** 2, axis=1)))
        f1_per_class = f1_score(y[val_idx], va_pred, average=None)
        models_summary[name] = {
            "train_correct": int((tr_pred == y[train_idx]).sum()),
            "train_total": int(len(train_idx)),
            "train_accuracy": round(float((tr_pred == y[train_idx]).mean()), 6),
            "val_correct": int((va_pred == y[val_idx]).sum()),
            "val_total": int(len(val_idx)),
            "val_accuracy": round(float((va_pred == y[val_idx]).mean()), 6),
            "val_macro_f1": round(float(f1_score(y[val_idx], va_pred, average="macro")), 6),
            "val_per_class_f1": [round(float(v), 4) for v in f1_per_class],
            "val_multiclass_brier": round(brier_val, 4),
            "cv5_mean": round(float(cv_scores.mean()), 6),
            "cv5_std": round(float(cv_scores.std()), 6),
            "cv5_scores": [round(float(s), 6) for s in cv_scores],
            "val_confusion_matrix": confusion_matrix(y[val_idx], va_pred).tolist(),
            "val_errors": val_errors,
            "probe_A_5.0_1.2_probs": [round(float(v), 4) for v in probe_a],
        }

    # 3D binary logistic regression diagnostics
    w2, w3, w4 = [float(v) for v in model3.coef_[0]]
    b3 = float(model3.intercept_[0])
    p3 = model3.predict_proba(X3)
    pred3 = model3.predict(X3)
    cv3_scores = cross_val_score(LogisticRegression(max_iter=1000), X3, y3, cv=cv)
    idx3 = np.where(mask3)[0]
    errors_3d = []
    for pos in np.where(pred3 != y3)[0]:
        errors_3d.append(
            {
                "iris_index": int(idx3[pos]),
                "sepal_width_cm": float(X3[pos, 0]),
                "petal_length_cm": float(X3[pos, 1]),
                "petal_width_cm": float(X3[pos, 2]),
                "true_species": iris_names[int(y3[pos])],
                "pred_species": iris_names[int(pred3[pos])],
                "p_virginica": round(float(p3[pos, 1]), 4),
            }
        )

    # Saved-state replay verification against learning_history.csv
    X_tr_s, X_va_s = scaler.transform(X[train_idx]), scaler.transform(X[val_idx])
    tr_calc = np.array([((X_tr_s @ weights[e] + biases[e]).argmax(1) == y[train_idx]).mean() for e in range(len(epochs))])
    va_calc = np.array([((X_va_s @ weights[e] + biases[e]).argmax(1) == y[val_idx]).mean() for e in range(len(epochs))])
    peak_val = float(val_acc.max())
    peak_epochs = epochs[np.isclose(val_acc, peak_val)]

    # Controlled 4-model ablation: generalization vs empty-corner OOD extrapolation (x3 > 5.0, x4 < 0.7)
    xx_ab, yy_ab = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    grid_ab = np.c_[xx_ab.ravel(), yy_ab.ravel()]
    ood_mask = (grid_ab[:, 0] > 5.0) & (grid_ab[:, 1] < 0.7)
    ablation_2d = {}
    for ab_name, ab_factory in [
        ("logistic_c1", lambda: LogisticRegression(max_iter=500)),
        ("svm_rbf", lambda: CalibratedClassifierCV(SVC(kernel="rbf"), ensemble=False)),
        ("forest_default", lambda: RandomForestClassifier(n_estimators=100, random_state=42)),
        ("forest_depth3", lambda: RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42)),
    ]:
        ab_model = ab_factory().fit(scaler.transform(X[train_idx]), y[train_idx])
        ab_vp = ab_model.predict(scaler.transform(X[val_idx]))
        ab_vpr = ab_model.predict_proba(scaler.transform(X[val_idx]))
        ab_brier = float(np.mean(np.sum((ab_vpr - np.eye(len(iris_names))[y[val_idx]]) ** 2, axis=1)))
        ab_cv = cross_val_score(make_pipeline(StandardScaler(), ab_factory()), X, y, cv=cv)
        ab_ood_pred = ab_model.predict(scaler.transform(grid_ab[ood_mask]))
        ab_pA = ab_model.predict_proba(scaler.transform([[5.0, 1.2]]))[0]
        ablation_2d[ab_name] = {
            "val_accuracy": round(float((ab_vp == y[val_idx]).mean()), 6),
            "val_correct": int((ab_vp == y[val_idx]).sum()),
            "val_macro_f1": round(float(f1_score(y[val_idx], ab_vp, average="macro")), 4),
            "val_multiclass_brier": round(ab_brier, 4),
            "cv5_mean": round(float(ab_cv.mean()), 6),
            "cv5_std": round(float(ab_cv.std()), 6),
            "ood_empty_corner_probes": int(ood_mask.sum()),
            "ood_setosa_rate": round(float((ab_ood_pred == 0).mean()), 4),
            "probe_A_probs": [round(float(v), 3) for v in ab_pA],
        }

    return {
        "split": {
            "train_total": int(len(train_idx)),
            "val_total": int(len(val_idx)),
            "train_per_class": np.bincount(y[train_idx]).tolist(),
            "val_per_class": np.bincount(y[val_idx]).tolist(),
        },
        "models_2d": models_summary,
        "ablation_2d": ablation_2d,
        "binary_3d": {
            "classes": [int(c) for c in model3.classes_],
            "coef_w2_w3_w4": [round(w2, 6), round(w3, 6), round(w4, 6)],
            "intercept_b": round(b3, 6),
            "x4_at_x2_3.0_x3_5.0": round(float(-(w2 * 3.0 + w3 * 5.0 + b3) / w4), 6),
            "in_sample_correct": int((pred3 == y3).sum()),
            "in_sample_total": int(len(y3)),
            "in_sample_accuracy": round(float((pred3 == y3).mean()), 6),
            "in_sample_confusion_matrix": confusion_matrix(y3, pred3).tolist(),
            "cv5_mean": round(float(cv3_scores.mean()), 6),
            "cv5_std": round(float(cv3_scores.std()), 6),
            "cv5_scores": [round(float(s), 6) for s in cv3_scores],
            "in_sample_errors": errors_3d,
        },
        "saved_states_replay": {
            "num_epochs": int(len(epochs)),
            "max_train_acc_diff_vs_csv": float(np.max(np.abs(tr_calc - train_acc))),
            "max_val_acc_diff_vs_csv": float(np.max(np.abs(va_calc - val_acc))),
            "peak_val_accuracy": round(peak_val, 6),
            "peak_val_epoch_range": [int(peak_epochs[0]), int(peak_epochs[-1])],
            "key_epochs": {
                str(ep): {
                    "train_accuracy": round(float(train_acc[ep]), 6),
                    "val_accuracy": round(float(val_acc[ep]), 6),
                }
                for ep in (0, 1, 15, 50, 100, 130, 171, 300)
            },
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Task #4 extensions and save verified metrics.")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--evidence", type=Path, default=Path("evidence"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.evidence.mkdir(parents=True, exist_ok=True)

    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train_idx, val_idx = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train_idx])
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    grid = np.c_[xx.ravel(), yy.ravel()]

    mask3 = y > 0
    X3 = iris.data[mask3][:, [1, 2, 3]]
    y3 = y[mask3]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)

    states = np.load(Path("data/learning_states.npz"))
    weights, biases = states["weights"], states["biases"]
    epochs, train_acc, val_acc = load_history(Path("data/learning_history.csv"))

    replay_png = args.out / "ext_learning_replay.png"
    replay_gif = args.out / "ext_learning_replay.gif"
    overlay_png = args.out / "ext_3d_overlay_and_slices.png"

    build_learning_replay_figure(
        replay_png, weights, biases, epochs, train_acc, val_acc, scaler, grid, xx.shape, X, y, val_idx
    )
    n_frames = build_learning_replay_gif(
        replay_gif, weights, biases, epochs, train_acc, val_acc, scaler, grid, xx.shape, X, y, val_idx
    )
    build_3d_overlay_and_slices_figure(overlay_png, model3, X3, y3)

    metrics = collect_metrics(
        X, y, train_idx, val_idx, scaler, list(iris.target_names),
        model3, X3, y3, mask3, weights, biases, epochs, train_acc, val_acc,
    )
    (args.evidence / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary_lines = [
        "=== Project 2 Verification Summary ===",
        f"2D Logistic Regression: train {metrics['models_2d']['logistic']['train_correct']}/105, val {metrics['models_2d']['logistic']['val_correct']}/45 ({metrics['models_2d']['logistic']['val_accuracy']*100:.1f}%), macro-F1 {metrics['models_2d']['logistic']['val_macro_f1']:.4f}, Brier {metrics['models_2d']['logistic']['val_multiclass_brier']:.4f}, 5-fold CV {metrics['models_2d']['logistic']['cv5_mean']*100:.1f}% +/- {metrics['models_2d']['logistic']['cv5_std']*100:.1f}%",
        f"2D Random Forest:       train {metrics['models_2d']['forest']['train_correct']}/105, val {metrics['models_2d']['forest']['val_correct']}/45 ({metrics['models_2d']['forest']['val_accuracy']*100:.1f}%), macro-F1 {metrics['models_2d']['forest']['val_macro_f1']:.4f}, Brier {metrics['models_2d']['forest']['val_multiclass_brier']:.4f}, 5-fold CV {metrics['models_2d']['forest']['cv5_mean']*100:.1f}% +/- {metrics['models_2d']['forest']['cv5_std']*100:.1f}%",
        f"3D Binary Logistic:     in-sample {metrics['binary_3d']['in_sample_correct']}/100 ({metrics['binary_3d']['in_sample_accuracy']*100:.1f}%), 5-fold CV {metrics['binary_3d']['cv5_mean']*100:.1f}% +/- {metrics['binary_3d']['cv5_std']*100:.1f}%, w={metrics['binary_3d']['coef_w2_w3_w4']}, b={metrics['binary_3d']['intercept_b']}",
        f"Saved-state replay diff vs CSV: train={metrics['saved_states_replay']['max_train_acc_diff_vs_csv']:.2e}, val={metrics['saved_states_replay']['max_val_acc_diff_vs_csv']:.2e}",
        f"Saved outputs: {replay_png}, {replay_gif} ({n_frames} frames), {overlay_png}",
    ]
    (args.evidence / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()

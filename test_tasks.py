"""Automated robustness and numerical-correctness tests for Project 2 plotting helpers."""
from __future__ import annotations

import csv
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import (
    _build_clipped_plane_grid,
    _compute_3d_bounds,
    draw_frame,
    plot_boundary_3d,
    plot_probabilities,
    plot_probability_3d,
    plot_regions,
)


class _ReversedBinaryModel:
    """Mock binary classifier whose classes_ order is reversed ([2, 1]) to test column alignment."""

    def __init__(self, base_model):
        self._base = base_model
        self.classes_ = np.array([2, 1])
        self.coef_ = -base_model.coef_
        self.intercept_ = -base_model.intercept_

    def predict_proba(self, X):
        return self._base.predict_proba(X)[:, ::-1]


class _NearVerticalBinaryModel:
    """Mock binary linear model whose x4 coefficient is zero/near-zero."""

    def __init__(self, w, b):
        self.classes_ = np.array([1, 2])
        self.coef_ = np.array([w], dtype=float)
        self.intercept_ = np.array([b], dtype=float)


class TestProject2Tasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        iris = load_iris()
        cls.X2 = iris.data[:, 2:4]
        cls.y = iris.target
        cls.class_names = iris.target_names
        cls.train_idx, cls.val_idx = train_test_split(
            np.arange(len(cls.y)), test_size=0.3, stratify=cls.y, random_state=42
        )
        cls.scaler = StandardScaler().fit(cls.X2[cls.train_idx])
        cls.model2 = LogisticRegression(max_iter=500).fit(
            cls.scaler.transform(cls.X2[cls.train_idx]), cls.y[cls.train_idx]
        )
        cls.xx, cls.yy = np.meshgrid(np.linspace(0.6, 7.3, 24), np.linspace(-0.1, 2.8, 18))
        cls.grid = np.c_[cls.xx.ravel(), cls.yy.ravel()]
        cls.proba2 = cls.model2.predict_proba(cls.scaler.transform(cls.grid)).reshape(*cls.xx.shape, 3)
        cls.region2 = cls.model2.classes_[cls.proba2.argmax(axis=2)]

        mask = cls.y > 0
        cls.X3 = iris.data[mask][:, [1, 2, 3]]
        cls.y3 = cls.y[mask]
        cls.model3 = LogisticRegression(max_iter=1000).fit(cls.X3, cls.y3)

    def test_plot_regions_valid_and_bad_shapes(self):
        fig, ax = plt.subplots()
        try:
            plot_regions(ax, self.xx, self.yy, self.region2, self.X2, self.y)
            self.assertIn("cm", ax.get_xlabel())
            self.assertIn("cm", ax.get_ylabel())
            with self.assertRaises(ValueError):
                plot_regions(ax, self.xx, self.yy, self.region2[:-1, :], self.X2, self.y)
            with self.assertRaises(ValueError):
                plot_regions(ax, self.xx, self.yy, self.region2, self.X2[:, :1], self.y)
        finally:
            plt.close(fig)

    def test_plot_probabilities_valid_and_bad_class_count(self):
        fig, axes = plt.subplots(1, 3)
        try:
            plot_probabilities(axes, self.xx, self.yy, self.proba2, self.class_names)
            for ax in axes:
                self.assertIn("cm", ax.get_xlabel())
            with self.assertRaises(ValueError):
                plot_probabilities(axes[:2], self.xx, self.yy, self.proba2, self.class_names)
        finally:
            plt.close(fig)

    def test_3d_plane_equation_residual_and_box_containment(self):
        bounds = _compute_3d_bounds(self.X3)
        x2_g, x3_g, x4_g = _build_clipped_plane_grid(self.model3, bounds)
        valid = ~np.isnan(x4_g)
        self.assertTrue(np.any(valid))
        w2, w3, w4 = self.model3.coef_[0]
        b = self.model3.intercept_[0]
        residual = np.abs(w2 * x2_g[valid] + w3 * x3_g[valid] + w4 * x4_g[valid] + b)
        self.assertLess(float(residual.max()), 1e-12)
        for vals, (lo, hi) in zip((x2_g[valid], x3_g[valid], x4_g[valid]), bounds):
            self.assertGreaterEqual(float(vals.min()), lo - 1e-9)
            self.assertLessEqual(float(vals.max()), hi + 1e-9)

    def test_3d_near_vertical_plane_solves_along_largest_axis(self):
        bounds = _compute_3d_bounds(self.X3)
        for w, b in (
            ([0.2, 2.5, 0.0], -13.1),
            ([0.0, 2.5, 1e-14], -12.5),
        ):
            mock = _NearVerticalBinaryModel(w, b)
            x2_g, x3_g, x4_g = _build_clipped_plane_grid(mock, bounds)
            valid = ~np.isnan(x2_g)
            self.assertTrue(np.any(valid))
            residual = np.abs(w[0] * x2_g[valid] + w[1] * x3_g[valid] + w[2] * x4_g[valid] + b)
            self.assertLess(float(residual.max()), 1e-12)
            for vals, (lo, hi) in zip((x2_g[valid], x3_g[valid], x4_g[valid]), bounds):
                self.assertGreaterEqual(float(vals.min()), lo - 1e-9)
                self.assertLessEqual(float(vals.max()), hi + 1e-9)
            fig = plt.figure()
            ax = fig.add_subplot(projection="3d")
            try:
                plot_boundary_3d(ax, mock, self.X3, self.y3)
            finally:
                plt.close(fig)

    def test_plot_boundary_3d_renders_and_validates(self):
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        try:
            plot_boundary_3d(ax, self.model3, self.X3, self.y3)
            self.assertIn("cm", ax.get_xlabel())
            self.assertIn("cm", ax.get_ylabel())
            self.assertIn("cm", ax.get_zlabel())
            with self.assertRaises(ValueError):
                plot_boundary_3d(ax, self.model3, self.X2, self.y)
        finally:
            plt.close(fig)

    def test_plot_probability_3d_respects_reversed_classes_order(self):
        fig1 = plt.figure()
        ax1 = fig1.add_subplot(projection="3d")
        fig2 = plt.figure()
        ax2 = fig2.add_subplot(projection="3d")
        try:
            plot_probability_3d(ax1, self.model3, self.X3, self.y3)
            plot_probability_3d(ax2, _ReversedBinaryModel(self.model3), self.X3, self.y3)
            # First Path3DCollection is the 3D probe grid; arrays must match identically
            c1 = np.asarray(ax1.collections[0].get_array())
            c2 = np.asarray(ax2.collections[0].get_array())
            self.assertLess(float(np.max(np.abs(c1 - c2))), 1e-12)
        finally:
            plt.close(fig1)
            plt.close(fig2)

    def test_draw_frame_tuple_dict_and_bad_weight_shape(self):
        states = np.load(Path("data/learning_states.npz"))
        W0, b0 = states["weights"][0], states["biases"][0]
        fig, ax = plt.subplots()
        try:
            draw_frame(ax, (W0, b0), self.grid, self.xx.shape, self.X2, self.y)
            draw_frame(
                ax,
                {"W": W0, "b": b0, "scaler": self.scaler, "epoch": 0, "train_acc": 0.267, "val_acc": 0.267},
                self.grid,
                self.xx.shape,
                self.X2,
                self.y,
            )
            with self.assertRaises(ValueError):
                draw_frame(ax, (np.zeros((3, 3)), b0), self.grid, self.xx.shape, self.X2, self.y)
        finally:
            plt.close(fig)

    def test_saved_states_match_csv_within_tolerance(self):
        states = np.load(Path("data/learning_states.npz"))
        W_all, b_all = states["weights"], states["biases"]
        tr_csv, va_csv = [], []
        with Path("data/learning_history.csv").open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                tr_csv.append(float(row["train_accuracy"]))
                va_csv.append(float(row["val_accuracy"]))
        X_tr_s = self.scaler.transform(self.X2[self.train_idx])
        X_va_s = self.scaler.transform(self.X2[self.val_idx])
        tr_calc = np.array([((X_tr_s @ W_all[e] + b_all[e]).argmax(1) == self.y[self.train_idx]).mean() for e in range(len(tr_csv))])
        va_calc = np.array([((X_va_s @ W_all[e] + b_all[e]).argmax(1) == self.y[self.val_idx]).mean() for e in range(len(va_csv))])
        self.assertLess(float(np.max(np.abs(tr_calc - np.array(tr_csv)))), 1e-15)
        self.assertLess(float(np.max(np.abs(va_calc - np.array(va_csv)))), 1e-15)


if __name__ == "__main__":
    unittest.main()

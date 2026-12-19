"""Smoke tests for Plotly chart helpers in src.visualization."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.visualization import (
    plot_actual_vs_predicted,
    plot_extension_distribution,
    plot_feature_importance,
    plot_glcm_bars,
    plot_intensity_histogram,
    plot_model_comparison,
    plot_orientation_polar,
    plot_residuals,
    plot_shap_bar,
    plot_shap_local_contributions,
)


class TestVisualization(unittest.TestCase):
    """Ensure every Plotly chart helper constructs valid figures without errors."""

    def test_all_plotly_helpers(self) -> None:
        gray = np.linspace(0, 255, 64 * 64, dtype=np.uint8).reshape(64, 64)
        self.assertIsNotNone(plot_intensity_histogram(gray))
        self.assertIsNotNone(
            plot_glcm_bars(
                {
                    "glcm_contrast": 1.2,
                    "glcm_dissimilarity": 0.4,
                    "glcm_homogeneity": 0.8,
                    "glcm_energy": 0.3,
                    "glcm_correlation": 0.9,
                }
            )
        )
        self.assertIsNotNone(plot_orientation_polar([10, 50, 90], [0.2, 0.5, 0.3]))
        self.assertIsNotNone(plot_extension_distribution({".png": 10, ".tif": 4}))
        self.assertIsNotNone(plot_actual_vs_predicted([1e-15, 1e-14], [1.2e-15, 0.8e-14], log_scale=True))
        self.assertIsNotNone(plot_residuals([-0.1, 0.05, 0.02, -0.04]))
        self.assertIsNotNone(plot_feature_importance({"glcm_contrast": 0.4, "edge_density": 0.6}))
        comp = pd.DataFrame(
            {
                "model_name": ["Random Forest Regressor", "Extra Trees Regressor"],
                "rmse_model_space": [0.3, 0.28],
            }
        )
        self.assertIsNotNone(plot_model_comparison(comp, "rmse_model_space"))
        shap_df = pd.DataFrame({"label": ["GLCM contrast", "Edge density"], "mean_abs_shap": [0.2, 0.1]})
        self.assertIsNotNone(plot_shap_bar(shap_df))
        self.assertIsNotNone(plot_shap_local_contributions(["GLCM contrast", "Edge density"], [0.15, -0.08]))


if __name__ == "__main__":
    unittest.main()

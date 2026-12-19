"""Unit tests for src.texture_analysis using deterministic synthetic arrays."""

from __future__ import annotations

import unittest

import numpy as np

from src.texture_analysis import (
    compute_contour_and_component_analysis,
    compute_glcm_features,
    compute_orientation_distribution,
    run_full_texture_analysis,
)


def _synthetic_banded_image(size: int = 128) -> np.ndarray:
    """Create a deterministic banded grayscale image strictly for software testing."""
    arr = np.full((size, size), 180, dtype=np.uint8)
    for y in range(16, size, 24):
        arr[y : y + 3, :] = 20
    return arr


class TestTextureAnalysis(unittest.TestCase):
    """Verify GLCM descriptors, contour/component analysis, and orientation metrics."""

    def test_glcm_features_keys_and_finiteness(self) -> None:
        gray = _synthetic_banded_image(128)
        feats = compute_glcm_features(gray, levels=32)
        expected = {
            "glcm_contrast",
            "glcm_dissimilarity",
            "glcm_homogeneity",
            "glcm_energy",
            "glcm_correlation",
        }
        self.assertEqual(set(feats.keys()), expected)
        for val in feats.values():
            self.assertTrue(np.isfinite(val))
        self.assertGreater(feats["glcm_contrast"], 0.0)

    def test_contours_and_components(self) -> None:
        gray = _synthetic_banded_image(128)
        edge_map = np.zeros_like(gray)
        edge_map[30, 10:110] = 255
        edge_map[70, 10:110] = 255
        info = compute_contour_and_component_analysis(edge_map, min_area=5, base_gray=gray)
        self.assertGreaterEqual(info["connected_components"], 2)
        self.assertEqual(info["overlay_rgb"].shape, (128, 128, 3))

    def test_orientation_distribution_detects_anisotropy(self) -> None:
        gray = _synthetic_banded_image(128)
        orient = compute_orientation_distribution(gray, num_bins=18)
        self.assertEqual(len(orient["bin_centers_deg"]), 18)
        self.assertEqual(len(orient["weights"]), 18)
        self.assertAlmostEqual(sum(orient["weights"]), 1.0, places=5)
        self.assertGreater(orient["anisotropy_index"], 0.5)

    def test_full_texture_pipeline(self) -> None:
        rgb = np.stack([_synthetic_banded_image(128)] * 3, axis=-1)
        out = run_full_texture_analysis(rgb, glcm_levels=16)
        self.assertIn("glcm", out)
        self.assertIn("contours", out)
        self.assertIn("orientation", out)
        self.assertIn("descriptors", out)


if __name__ == "__main__":
    unittest.main()

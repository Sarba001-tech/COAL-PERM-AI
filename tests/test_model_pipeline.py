"""Unit tests for group-aware ML training, prediction, and XAI narratives.

Note: Uses deterministic synthetic numbers strictly to verify software logic
(schema validation, leakage-free group splitting, log10 transform inversion,
and strict JSON output). These values are NOT real coalfield measurements.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_METADATA_FILENAME, DEFAULT_MODEL_FILENAME, FEATURE_COLUMNS
from src.explainability import generate_local_narrative
from src.model_training import train_ensemble_models, validate_labels_and_match
from src.prediction import load_model_bundle, load_model_metadata, predict_from_features


def _synthetic_pipeline_dataset(n_samples: int = 8, images_per_sample: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    feat_rows = []
    label_rows = []
    for s in range(n_samples):
        sid = f"SYNTH_TEST_{s:03d}"
        base_val = 10.0 ** (-15.0 + s * 0.25)
        label_rows.append({"sample_id": sid, "permeability_m2": base_val})
        for j in range(images_per_sample):
            row = {"sample_id": sid, "image_name": f"{sid}_{j}.png"}
            for col in FEATURE_COLUMNS:
                row[col] = float(rng.uniform(0.05, 1.0) + s * 0.1)
            feat_rows.append(row)
    return pd.DataFrame(feat_rows), pd.DataFrame(label_rows)


class TestModelPipeline(unittest.TestCase):
    """Verify leakage-free group training, serialization, inference, and narratives."""

    def test_end_to_end_training_and_inference(self) -> None:
        features_df, labels_df = _synthetic_pipeline_dataset(n_samples=8, images_per_sample=2)
        val = validate_labels_and_match(labels_df, features_df)
        self.assertTrue(val["is_valid"])
        self.assertTrue(val["can_train"])
        self.assertTrue(val["all_positive"])
        self.assertEqual(val["matched_unique_samples"], 8)

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            reports_dir = Path(tmp) / "reports"
            run = train_ensemble_models(
                val["merged_df"],
                feature_columns=FEATURE_COLUMNS,
                selected_model_names=["Random Forest Regressor", "Extra Trees Regressor"],
                test_size=0.25,
                use_log10_target=True,
                is_synthetic=True,
                save_dir=models_dir,
                report_dir=reports_dir,
            )
            self.assertTrue((models_dir / DEFAULT_MODEL_FILENAME).is_file())
            self.assertTrue((models_dir / DEFAULT_METADATA_FILENAME).is_file())
            self.assertTrue((reports_dir / "model_evaluation_report.json").is_file())

            # Strict JSON parse (no bare NaN/Infinity tokens)
            raw_json = (models_dir / DEFAULT_METADATA_FILENAME).read_text(encoding="utf-8")
            parsed = json.loads(raw_json, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Bad JSON: {c}")))
            self.assertTrue(parsed["is_leakage_free"])
            self.assertTrue(parsed["is_synthetic_data"])
            self.assertEqual(parsed["feature_schema_version"], "1.0")

            bundle = load_model_bundle(models_dir / DEFAULT_MODEL_FILENAME)
            meta = load_model_metadata(models_dir / DEFAULT_METADATA_FILENAME)
            self.assertIsNotNone(bundle)
            self.assertIsNotNone(meta)

            sample_row = features_df.iloc[0].to_dict()
            pred = predict_from_features(bundle, sample_row)
            self.assertEqual(len(pred["permeability_m2"]), 1)
            self.assertGreater(pred["permeability_m2"][0], 0.0)
            self.assertEqual(pred["model_name"], run["best_model_name"])

            narrative = generate_local_narrative(
                FEATURE_COLUMNS,
                np.linspace(-0.2, 0.3, len(FEATURE_COLUMNS)),
                log10_transformed=True,
                top_k=3,
            )
            self.assertEqual(len(narrative), 3)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for src.data_inventory using temporary directories."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import MANIFEST_COLUMNS
from src.data_inventory import (
    build_manifest,
    discover_image_files,
    get_or_create_thumbnail,
    load_manifest,
    summarize_manifest,
)


class TestDataInventory(unittest.TestCase):
    """Verify lazy manifest generation, corrupt-file handling, and thumbnail caching."""

    def test_manifest_lifecycle_with_corrupt_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "DeepRock-SR"
            sample_dir = root / "CORE_001"
            sample_dir.mkdir(parents=True)

            # Save one valid PNG and one corrupt JPG strictly for software testing
            valid_img = sample_dir / "slice_01.png"
            Image.fromarray(np.full((64, 80, 3), 120, dtype=np.uint8)).save(valid_img)
            corrupt_img = sample_dir / "broken.jpg"
            corrupt_img.write_bytes(b"not-a-jpeg")
            (sample_dir / "ignore.txt").write_text("ignored", encoding="utf-8")

            found = discover_image_files(root)
            self.assertEqual(len(found), 2)

            manifest_csv = Path(tmp) / "processed" / "manifest.csv"
            df = build_manifest(root, output_csv=manifest_csv)
            self.assertTrue(manifest_csv.is_file())
            self.assertEqual(list(df.columns), MANIFEST_COLUMNS)
            self.assertEqual(len(df), 2)

            reloaded = load_manifest(manifest_csv)
            summary = summarize_manifest(reloaded)
            self.assertEqual(summary["total_images"], 2)
            self.assertEqual(summary["readable_images"], 1)
            self.assertEqual(summary["unreadable_images"], 1)
            self.assertEqual(summary["unique_samples"], 1)

            thumbs_dir = Path(tmp) / "processed" / "thumbnails"
            thumb1 = get_or_create_thumbnail(valid_img, thumbnails_dir=thumbs_dir, size=(32, 32))
            self.assertIsNotNone(thumb1)
            self.assertLessEqual(max(thumb1.size), 32)
            # Second call hits disk cache
            thumb2 = get_or_create_thumbnail(valid_img, thumbnails_dir=thumbs_dir, size=(32, 32))
            self.assertIsNotNone(thumb2)
            self.assertIsNone(get_or_create_thumbnail(corrupt_img, thumbnails_dir=thumbs_dir))


if __name__ == "__main__":
    unittest.main()

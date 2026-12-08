#!/usr/bin/env python3
"""Headless unit tests for ui.py (no GUI window required)."""

from __future__ import annotations

import queue
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sort_photos as sp
import test_sort_photos as tsp
import ui


class TestPhotoEventSorterUI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.in_dir = self.root / "input"
        self.in_dir.mkdir()
        self.out_dir = self.root / "output"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_preset_models_include_recommended_list(self) -> None:
        for expected in (
            "qwen2.5vl:3b",
            "qwen2.5vl:7b",
            "llama3.2-vision:11b",
            "llava:7b",
            "moondream",
        ):
            self.assertIn(expected, ui.PRESET_MODELS)

    def test_validate_and_build_config_valid_and_custom_model(self) -> None:
        cfg = ui.validate_and_build_config(
            input_dirs=[str(self.in_dir)],
            output_dir=str(self.out_dir),
            model="custom-vision:latest",
            ollama_url="http://localhost:11434",
            no_ai=False,
            gap_hours="24",
            gap_km="10.5",
            mode="copy",
            dry_run=True,
        )
        self.assertEqual(cfg.model, "custom-vision:latest")
        self.assertEqual(cfg.gap_hours, 24.0)
        self.assertEqual(cfg.gap_km, 10.5)
        self.assertTrue(cfg.dry_run)
        self.assertEqual(cfg.mode, "copy")

    def test_validate_and_build_config_rejects_invalid_inputs(self) -> None:
        # No input folders
        with self.assertRaises(ValueError):
            ui.validate_and_build_config(
                input_dirs=[],
                output_dir=str(self.out_dir),
                model="qwen2.5vl:3b",
                ollama_url="http://localhost:11434",
                no_ai=False,
                gap_hours="12",
                gap_km="25",
                mode="copy",
                dry_run=True,
            )

        # Nonexistent input folder
        with self.assertRaises(ValueError):
            ui.validate_and_build_config(
                input_dirs=[str(self.root / "does_not_exist")],
                output_dir=str(self.out_dir),
                model="qwen2.5vl:3b",
                ollama_url="http://localhost:11434",
                no_ai=False,
                gap_hours="12",
                gap_km="25",
                mode="copy",
                dry_run=True,
            )

        # Missing output folder
        with self.assertRaises(ValueError):
            ui.validate_and_build_config(
                input_dirs=[str(self.in_dir)],
                output_dir="   ",
                model="qwen2.5vl:3b",
                ollama_url="http://localhost:11434",
                no_ai=False,
                gap_hours="12",
                gap_km="25",
                mode="copy",
                dry_run=True,
            )

        # Non-positive gap hours
        with self.assertRaises(ValueError):
            ui.validate_and_build_config(
                input_dirs=[str(self.in_dir)],
                output_dir=str(self.out_dir),
                model="qwen2.5vl:3b",
                ollama_url="http://localhost:11434",
                no_ai=False,
                gap_hours="0",
                gap_km="25",
                mode="copy",
                dry_run=True,
            )

        # Negative gap km
        with self.assertRaises(ValueError):
            ui.validate_and_build_config(
                input_dirs=[str(self.in_dir)],
                output_dir=str(self.out_dir),
                model="qwen2.5vl:3b",
                ollama_url="http://localhost:11434",
                no_ai=False,
                gap_hours="12",
                gap_km="-5",
                mode="copy",
                dry_run=True,
            )

        # Blank model when AI is enabled
        with self.assertRaises(ValueError):
            ui.validate_and_build_config(
                input_dirs=[str(self.in_dir)],
                output_dir=str(self.out_dir),
                model="  ",
                ollama_url="http://localhost:11434",
                no_ai=False,
                gap_hours="12",
                gap_km="25",
                mode="copy",
                dry_run=True,
            )

    def test_format_cluster_rows(self) -> None:
        manifest = {
            "clusters": [
                {
                    "folder_name": "2025-07_yosemite_hike",
                    "photo_count": 12,
                    "start_time": "2025-07-14T09:00:00",
                    "end_time": "2025-07-14T15:30:00",
                },
                {
                    "folder_name": "2025-08_coast_roadtrip",
                    "photo_count": 30,
                    "start_time": "2025-08-01T10:00:00",
                    "end_time": "2025-08-03T18:00:00",
                },
                {
                    "folder_name": "unknown-date_unsorted",
                    "photo_count": 2,
                    "start_time": None,
                    "end_time": None,
                },
            ]
        }
        rows = ui.format_cluster_rows(manifest)
        self.assertEqual(
            rows,
            [
                ("2025-07_yosemite_hike", "12", "2025-07-14"),
                ("2025-08_coast_roadtrip", "30", "2025-08-01 to 2025-08-03"),
                ("unknown-date_unsorted", "2", "Unknown date"),
            ],
        )

    def test_sort_worker_emits_logs_and_manifest_in_background(self) -> None:
        tsp.create_test_jpeg(
            self.in_dir / "photo1.jpg",
            dt_original="2025:07:14 09:00:00",
        )
        tsp.create_test_jpeg(
            self.in_dir / "photo2.jpg",
            dt_original="2025:07:14 10:00:00",
        )

        cfg = ui.validate_and_build_config(
            input_dirs=[str(self.in_dir)],
            output_dir=str(self.out_dir),
            model="",
            ollama_url="",
            no_ai=True,
            gap_hours="12",
            gap_km="25",
            mode="copy",
            dry_run=True,
        )
        q: queue.Queue = queue.Queue()
        worker = ui.SortWorker(cfg, q)
        worker.start()
        worker.join(timeout=10.0)

        events = []
        while not q.empty():
            events.append(q.get_nowait())

        kinds = [e[0] for e in events]
        self.assertIn("log", kinds)
        self.assertEqual(kinds[-1], "done")
        manifest = events[-1][1]
        self.assertEqual(manifest["total_photos"], 2)
        self.assertEqual(manifest["total_clusters"], 1)
        self.assertTrue(manifest["dry_run"])
        self.assertFalse(self.out_dir.exists())


if __name__ == "__main__":
    unittest.main()

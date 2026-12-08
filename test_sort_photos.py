#!/usr/bin/env python3
"""Unit tests for sort_photos.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sort_photos as sp


def _decimal_to_dms(deg: float) -> tuple[float, float, float]:
    abs_deg = abs(deg)
    d = int(abs_deg)
    m_float = (abs_deg - d) * 60.0
    m = int(m_float)
    s_float = (m_float - m) * 60.0
    return (float(d), float(m), round(s_float, 4))


def create_test_jpeg(
    path: Path,
    color: tuple[int, int, int] = (120, 180, 220),
    size: tuple[int, int] = (160, 120),
    dt_original: str | None = None,
    gps: tuple[float, float] | None = None,
    make: str | None = None,
    model: str | None = None,
) -> Path:
    """Create a real JPEG with optional EXIF DateTimeOriginal, GPSInfo, and camera info."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    exif = img.getexif()

    if make:
        exif[sp.TAG_MAKE] = make
    if model:
        exif[sp.TAG_MODEL] = model
    if dt_original:
        exif[sp.TAG_DATETIME] = dt_original
        exif.get_ifd(sp.TAG_EXIF_OFFSET)[sp.TAG_DATETIME_ORIGINAL] = dt_original
    if gps is not None:
        lat, lon = gps
        gps_ifd = exif.get_ifd(sp.TAG_GPS_INFO)
        gps_ifd[1] = "N" if lat >= 0 else "S"
        gps_ifd[2] = _decimal_to_dms(lat)
        gps_ifd[3] = "E" if lon >= 0 else "W"
        gps_ifd[4] = _decimal_to_dms(lon)

    img.save(path, format="JPEG", exif=exif.tobytes() if exif else b"")
    return path


class TestPhotoEventSorter(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_extract_metadata_exif_and_gps(self) -> None:
        photo = create_test_jpeg(
            self.root / "in" / "yosemite.jpg",
            size=(320, 240),
            dt_original="2025:07:14 09:30:00",
            gps=(37.8651, -119.5383),
            make="Apple",
            model="iPhone 15 Pro",
        )
        meta = sp.extract_metadata(photo)
        self.assertEqual(meta.taken_at, datetime(2025, 7, 14, 9, 30, 0))
        self.assertEqual(meta.date_source, "exif")
        self.assertIsNotNone(meta.latitude)
        self.assertIsNotNone(meta.longitude)
        self.assertAlmostEqual(meta.latitude, 37.8651, places=3)
        self.assertAlmostEqual(meta.longitude, -119.5383, places=3)
        self.assertEqual(meta.camera_make, "Apple")
        self.assertEqual(meta.camera_model, "iPhone 15 Pro")
        self.assertEqual((meta.width, meta.height), (320, 240))

    def test_extract_metadata_missing_exif_and_mtime_fallback(self) -> None:
        photo = create_test_jpeg(self.root / "in" / "no_exif.jpg")
        meta_no_fallback = sp.extract_metadata(photo, fallback_mtime=False)
        self.assertIsNone(meta_no_fallback.taken_at)
        self.assertEqual(meta_no_fallback.date_source, "none")

        meta_with_fallback = sp.extract_metadata(photo, fallback_mtime=True)
        self.assertIsNotNone(meta_with_fallback.taken_at)
        self.assertEqual(meta_with_fallback.date_source, "mtime")

    def test_clustering_by_time_and_location(self) -> None:
        # Cluster 1: Yosemite morning (2 photos, 1 hour apart, same location)
        p1 = create_test_jpeg(
            self.root / "a" / "p1.jpg",
            dt_original="2025:07:14 09:00:00",
            gps=(37.8651, -119.5383),
        )
        p2 = create_test_jpeg(
            self.root / "b" / "p2.jpg",
            dt_original="2025:07:14 10:00:00",
            gps=(37.8660, -119.5390),
        )
        # Cluster 2: Same day 3 hours later, but >25km away (San Francisco)
        p3 = create_test_jpeg(
            self.root / "b" / "p3.jpg",
            dt_original="2025:07:14 13:00:00",
            gps=(37.7749, -122.4194),
        )
        # Cluster 3: Next month (>12h gap)
        p4 = create_test_jpeg(
            self.root / "a" / "p4.jpg",
            dt_original="2025:08:02 18:00:00",
            gps=(37.7749, -122.4194),
        )
        # Cluster 4: Undated photo
        p5 = create_test_jpeg(self.root / "a" / "p5.jpg")

        scanned = sp.scan_photos([self.root / "a", self.root / "b"])
        self.assertEqual(len(scanned), 5)

        metas = [sp.extract_metadata(p) for p in scanned]
        clusters = sp.cluster_photos(metas, gap_hours=12.0, gap_km=25.0)
        self.assertEqual(len(clusters), 4)
        self.assertEqual(len(clusters[0].photos), 2)
        self.assertEqual(len(clusters[1].photos), 1)
        self.assertEqual(len(clusters[2].photos), 1)
        self.assertEqual(len(clusters[3].photos), 1)
        self.assertIsNone(clusters[3].start_time)

    def test_sanitize_slug(self) -> None:
        self.assertEqual(sp.sanitize_slug("Yosemite Hike!"), "yosemite_hike")
        self.assertEqual(sp.sanitize_slug("2025-07 Yosemite Hike"), "yosemite_hike")
        self.assertEqual(sp.sanitize_slug("  \"Beach Sunset\"\nExtra line"), "beach_sunset")
        self.assertEqual(sp.sanitize_slug("!!!"), "event")
        self.assertLessEqual(len(sp.sanitize_slug("a" * 80, max_length=32)), 32)

    def test_collision_handling_and_dry_run_vs_copy(self) -> None:
        # Two photos with identical filenames in different input folders, same event
        p1 = create_test_jpeg(
            self.root / "dir1" / "IMG_0001.jpg",
            dt_original="2025:07:14 09:00:00",
        )
        p2 = create_test_jpeg(
            self.root / "dir2" / "IMG_0001.jpg",
            dt_original="2025:07:14 09:15:00",
        )
        out_dir = self.root / "sorted"

        # Dry run should not create output directory or copy files
        rc = sp.main(
            [
                "--input",
                str(self.root / "dir1"),
                str(self.root / "dir2"),
                "--output",
                str(out_dir),
                "--no-ai",
                "--dry-run",
            ]
        )
        self.assertEqual(rc, 0)
        self.assertFalse(out_dir.exists())

        # Copy mode should create folder, preserve originals, and avoid overwriting
        rc = sp.main(
            [
                "--input",
                str(self.root / "dir1"),
                str(self.root / "dir2"),
                "--output",
                str(out_dir),
                "--no-ai",
                "--mode",
                "copy",
            ]
        )
        self.assertEqual(rc, 0)
        self.assertTrue(p1.exists())
        self.assertTrue(p2.exists())

        manifest_path = out_dir / "sort_manifest.json"
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["total_photos"], 2)
        self.assertEqual(manifest["total_clusters"], 1)

        dest_names = sorted(Path(f["destination"]).name for f in manifest["files"])
        self.assertEqual(dest_names, ["IMG_0001.jpg", "IMG_0001_1.jpg"])
        for f in manifest["files"]:
            self.assertTrue(Path(f["destination"]).exists())

    def test_ollama_integration_with_mock_server(self) -> None:
        received_requests: list[dict] = []

        class MockOllamaHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8")
                received_requests.append(json.loads(body))
                response = {
                    "model": "qwen2.5vl:3b",
                    "message": {"role": "assistant", "content": "Yosemite Valley Hike!"},
                    "done": True,
                }
                encoded = json.dumps(response).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: object) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), MockOllamaHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            create_test_jpeg(
                self.root / "photos" / "trail_1.jpg",
                dt_original="2025:07:14 10:00:00",
                gps=(37.7456, -119.5936),
            )
            create_test_jpeg(
                self.root / "photos" / "trail_2.jpg",
                dt_original="2025:07:14 11:30:00",
                gps=(37.7460, -119.5940),
            )
            out_dir = self.root / "out_ai"
            rc = sp.main(
                [
                    "--input",
                    str(self.root / "photos"),
                    "--output",
                    str(out_dir),
                    "--model",
                    "qwen2.5vl:3b",
                    "--ollama-url",
                    f"http://127.0.0.1:{port}",
                    "--mode",
                    "copy",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(received_requests), 1)
            req = received_requests[0]
            self.assertEqual(req["model"], "qwen2.5vl:3b")
            self.assertEqual(len(req["messages"][0]["images"]), 2)
            self.assertIn("Date range:", req["messages"][0]["content"])

            expected_folder = out_dir / "2025-07_yosemite_valley_hike"
            self.assertTrue(expected_folder.is_dir())
            self.assertTrue((expected_folder / "trail_1.jpg").exists())
            self.assertTrue((expected_folder / "trail_2.jpg").exists())
        finally:
            server.shutdown()
            server.server_close()

    def test_ensure_heif_support_auto_install_success(self) -> None:
        registered = []
        fake_mod = SimpleNamespace(register_heif_opener=lambda: registered.append(True))
        logs: list[str] = []
        import_calls = {"n": 0}

        def fake_import(name: str):
            import_calls["n"] += 1
            if import_calls["n"] == 1:
                raise ImportError("No module named 'pillow_heif'")
            return fake_mod

        fake_proc = subprocess.CompletedProcess(
            args=[sys.executable, "-m", "pip", "install", "pillow-heif"],
            returncode=0,
            stdout="Successfully installed pillow-heif",
            stderr="",
        )

        with (
            mock.patch.object(sp, "HEIF_SUPPORTED", False),
            mock.patch.object(sp, "_HEIF_INSTALL_ATTEMPTED", False),
            mock.patch.object(sp.importlib, "import_module", side_effect=fake_import),
            mock.patch.object(sp.subprocess, "run", return_value=fake_proc) as mock_run,
        ):
            ok = sp.ensure_heif_support(auto_install=True, progress_cb=logs.append)
            self.assertTrue(ok)
            self.assertEqual(len(registered), 1)
            mock_run.assert_called_once()
            self.assertTrue(any("installing pillow-heif" in m.lower() for m in logs))

    def test_ensure_heif_support_auto_install_failure_fallback_and_cached(self) -> None:
        logs: list[str] = []
        fake_proc = subprocess.CompletedProcess(
            args=[sys.executable, "-m", "pip", "install", "pillow-heif"],
            returncode=1,
            stdout="",
            stderr="ERROR: Could not find a version",
        )

        with (
            mock.patch.object(sp, "HEIF_SUPPORTED", False),
            mock.patch.object(sp, "_HEIF_INSTALL_ATTEMPTED", False),
            mock.patch.object(
                sp.importlib,
                "import_module",
                side_effect=ImportError("No module named 'pillow_heif'"),
            ),
            mock.patch.object(sp.subprocess, "run", return_value=fake_proc) as mock_run,
        ):
            ok_first = sp.ensure_heif_support(auto_install=True, progress_cb=logs.append)
            ok_second = sp.ensure_heif_support(auto_install=True, progress_cb=logs.append)
            self.assertFalse(ok_first)
            self.assertFalse(ok_second)
            # Only attempted once per process
            mock_run.assert_called_once()
            self.assertTrue(any("failed" in m.lower() for m in logs))

    def test_ensure_heif_support_disabled_skips_pip(self) -> None:
        with (
            mock.patch.object(sp, "HEIF_SUPPORTED", False),
            mock.patch.object(sp, "_HEIF_INSTALL_ATTEMPTED", False),
            mock.patch.object(
                sp.importlib,
                "import_module",
                side_effect=ImportError("No module named 'pillow_heif'"),
            ),
            mock.patch.object(sp.subprocess, "run") as mock_run,
        ):
            ok = sp.ensure_heif_support(auto_install=False)
            self.assertFalse(ok)
            mock_run.assert_not_called()


if __name__ == "__main__":
    unittest.main()

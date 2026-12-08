# Sorting Messy Photo Folders into Events with Python and Local Vision AI (Ollama)

Most photo libraries end up scattered across phone exports, SD cards, old laptops, and `DCIM` folders named `100APPLE` or `New Folder (3)`. Sorting them by date alone (`2025/07/`) is easy, but it still leaves you opening dozens of folders to remember which weekend was the Yosemite hike and which one was a friend's birthday dinner.

Uploading thousands of personal photos to a cloud vision API just to name folders is expensive and a poor privacy trade-off. A better approach is to combine **deterministic EXIF metadata clustering** with a **small local vision model running in Ollama** — keeping every photo on your machine while turning raw folders into clean `YYYY-MM_<event_name>` directories.

---

## Why Metadata + Local Vision AI Works Better Than Either Alone

Neither approach solves the problem well on its own:

- **Metadata alone** (`DateTimeOriginal` + GPS) is fast and reliable for grouping photos that belong to the same event, and it gives you exact dates. What it cannot tell you is *what happened* — whether a cluster of 40 photos from Saturday evening is a concert, a family dinner, or a sunset walk.
- **Vision AI alone** can describe what is in a photo, but running a vision model on every single image in a 5,000-photo archive is slow, inconsistent across individual frames, and still doesn't know how to group photos into coherent multi-hour events.

Combining them plays to each side's strengths:

1. **EXIF timestamps and GPS coordinates** do the heavy lifting of clustering photos into events.
2. **A local vision model** only looks at a small handful of representative photos per cluster (by default, up to 4 evenly spaced images, resized in memory) plus a short metadata summary, and returns a 2–4 word event name.

If you have 800 photos spanning 12 events, the vision model only runs 12 times instead of 800.

---

## Architecture Overview

The script in `sort_photos.py` uses Python's standard library plus `Pillow` as its only required dependency. The pipeline has six stages:

```text
Input Folders (--input dir1 dir2 ...)
  │
  ▼
1. Scan recursively for images (.jpg, .jpeg, .png, .webp, .heic, .heif, .tiff)
  │
  ▼
2. Extract EXIF metadata (DateTimeOriginal, GPS lat/lon, camera, dimensions)
  │
  ▼
3. Cluster into events by time gap (--gap-hours) and GPS distance (--gap-km)
  │
  ▼
4. Pick up to N evenly spaced sample photos per cluster & resize in memory
  │
  ▼
5. Ask local Ollama (/api/chat) for a short event name (or --no-ai fallback)
  │
  ▼
6. Sanitize slug -> YYYY-MM_<event_name>, copy/move safely, write sort_manifest.json
```

---

## Choosing a Local Ollama Vision Model

Different machines have different RAM and GPU budgets. The script ships with a curated list of small-to-medium Ollama vision models (run `--list-models` to print them) and accepts any custom model via `--model <name>`:

| Model | Approximate Size | When to Use It |
|---|---|---|
| `qwen2.5vl:3b` *(default)* | Small (~3B) | Good default balance of speed and scene-naming quality on a typical laptop. |
| `qwen2.5vl:7b` | Medium (~7B) | Stronger recognition of landmarks, activities, and subtle context when you have more RAM/VRAM. |
| `llama3.2-vision:11b` | Large (~11B) | Capable general vision model for machines with ample memory. |
| `llava:7b` | Medium (~7B) | Widely available baseline vision model in Ollama. |
| `moondream` | Tiny (~1.8B) | Very lightweight; useful on low-RAM or CPU-only setups where speed matters most. |

Pull any model locally before running:

```bash
ollama pull qwen2.5vl:3b
```

If Ollama isn't running or you just want deterministic date/location-based folders, pass `--no-ai`.

---

## Walkthrough of Key Code Pieces

### 1. EXIF Date and GPS Extraction

`extract_metadata()` reads EXIF directly with Pillow's `getexif()` and `get_ifd()` (checking `DateTimeOriginal`, `DateTimeDigitized`, and `DateTime`), and converts EXIF GPS degrees/minutes/seconds into signed decimal degrees:

```python
exif_ifd = exif.get_ifd(TAG_EXIF_OFFSET) if hasattr(exif, "get_ifd") else {}
raw_dt = (
    exif_ifd.get(TAG_DATETIME_ORIGINAL)
    or exif_ifd.get(TAG_DATETIME_DIGITIZED)
    or exif.get(TAG_DATETIME_ORIGINAL)
    or exif.get(TAG_DATETIME)
)
```

If `pillow-heif` is installed, the script registers it automatically so `.heic`/`.heif` files open through Pillow. If `exiftool` is installed on your `PATH`, you can also pass `--use-exiftool` to use it for metadata extraction.

Photos without EXIF dates are kept in an `unknown-date` cluster by default rather than silently guessing from file modification times (which are often overwritten when copying files between drives). If you *do* want to fall back to `mtime`, pass `--fallback-mtime`.

### 2. Time + Location Clustering

`cluster_photos()` sorts dated photos chronologically and starts a new `EventCluster` whenever either:

- The gap since the previous photo exceeds `--gap-hours` (default `12.0` hours), or
- Both the current photo and the last GPS-tagged photo in the cluster have coordinates, and the great-circle distance (`haversine_km`) exceeds `--gap-km` (default `25.0` km).

This handles both multi-day gaps and same-day travel (for example, a morning hike in one park followed by dinner in another city a few hours later).

### 3. Representative Sampling and Local Ollama Naming

Instead of sending every photo in a cluster at full resolution, `select_representative_photos()` picks up to `--max-samples` (default `4`) evenly spaced photos across the cluster. Each sample is resized in memory to a maximum edge of `768px` and JPEG-encoded to base64 before calling Ollama's local `/api/chat` endpoint:

```python
payload = {
    "model": model,
    "stream": False,
    "messages": [
        {
            "role": "user",
            "content": prompt,
            "images": encoded_images,
        }
    ],
}
```

The prompt includes the photo count, date range, and GPS centroid (or an opt-in place name if `--geocode` is enabled), and instructs the model to reply with only a 2–4 word lowercase event name.

### 4. Slug Sanitization and Safe File Operations

Models occasionally return punctuation, quotes, extra lines, or echo the year/month back. `sanitize_slug()` strips those out, lowercases the text, replaces non-alphanumeric runs with underscores, and truncates to a safe length before building `YYYY-MM_<event_name>`.

When writing files:

- **`--mode copy` is the default** so your original folders remain untouched. (`--mode move` is available once you trust the output.)
- **`--dry-run`** prints every planned event folder and photo count without creating directories or touching files.
- **Collision handling** (`resolve_collision()`) appends `_1`, `_2`, etc. if two photos share a filename (for instance, `IMG_0001.jpg` from two different SD cards), so nothing is ever overwritten silently.
- **Manifest logging** writes `sort_manifest.json` in the output directory with every source path, destination path, cluster ID, extracted metadata summary, and model used.

---

## Privacy and Safety by Default

- **Zero automatic network calls:** EXIF parsing, clustering, and Ollama inference all run locally on your machine.
- **Opt-in geocoding:** Reverse geocoding via OpenStreetMap Nominatim is disabled by default and only runs if you explicitly pass `--geocode`.
- **Reversible workflow:** Start with `--dry-run`, inspect the planned folder names, then run with `--mode copy` and keep `sort_manifest.json` as an audit trail.

---

## Trade-offs and Limitations

- **Photos without EXIF dates:** Screenshots, messaging-app downloads, and stripped exports often lack `DateTimeOriginal`. By default they land in `unknown-date_*`; `--fallback-mtime` helps only if file timestamps are still accurate.
- **Multi-day trips:** A fixed `--gap-hours 12` threshold may split a 4-day vacation into separate daily clusters if you sleep longer than 12 hours between photos. Raising `--gap-hours` (e.g., `36` or `48`) merges multi-day trips at the cost of occasionally merging adjacent weekend events.
- **Small vision model hallucinations:** 2B–3B vision models are great for broad scenes (`beach_sunset`, `birthday_dinner`, `mountain_hike`), but they can misidentify specific landmarks or indoor events. Always preview with `--dry-run` before moving files.
- **HEIC/HEIF support:** Standard Pillow does not decode Apple HEIC files out of the box. Install `pillow-heif` (`pip install pillow-heif`) or pass `--use-exiftool` if your archive is mostly iPhone HEIC photos.

---

## Desktop UI (`tkinter` + `ttk`)

If you prefer a desktop interface over CLI flags, `ui.py` wraps the same `sort_photos.py` pipeline using Python's built-in `tkinter` and `ttk` widgets (zero extra dependencies):

```bash
python3 ui.py
```

From the window you can:

- Add or remove multiple input folders and pick an output folder.
- Choose a preset Ollama vision model (`qwen2.5vl:3b`, `qwen2.5vl:7b`, `llama3.2-vision:11b`, `llava:7b`, `moondream`), type any custom Ollama model name, configure the Ollama URL, or toggle **Skip AI (`--no-ai`)**.
- Adjust **Gap Hours**, **Gap km**, **Copy** vs **Move**, and **Dry Run** (checked by default for safety).
- Run the sort on a background thread with live progress logs and an event cluster summary table (`YYYY-MM_<event_name>`, photo count, and date range).

---

## How to Run It

Install Pillow (and optionally `pillow-heif` for HEIC files):

```bash
pip install -r requirements.txt
```

List the recommended local vision models:

```bash
python3 sort_photos.py --list-models
```

Preview how your folders will be grouped without modifying any files:

```bash
python3 sort_photos.py \
  --input ~/Pictures/PhoneExport ~/Pictures/SDCard \
  --output ~/Pictures/SortedEvents \
  --model qwen2.5vl:3b \
  --dry-run
```

Run for real in safe copy mode:

```bash
python3 sort_photos.py \
  --input ~/Pictures/PhoneExport ~/Pictures/SDCard \
  --output ~/Pictures/SortedEvents \
  --model qwen2.5vl:3b \
  --mode copy
```

Or run completely without Ollama using deterministic date/location names:

```bash
python3 sort_photos.py \
  --input ~/Pictures/PhoneExport \
  --output ~/Pictures/SortedEvents \
  --no-ai \
  --mode copy
```

Run the unit test suite:

```bash
python3 -m unittest -v
```

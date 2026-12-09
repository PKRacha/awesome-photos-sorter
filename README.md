# awesome-photos-sorter

Sort messy photo folders into `YYYY-MM_<event_name>` directories using EXIF/GPS metadata clustering and a local [Ollama](https://ollama.com/) vision model — with both a CLI (`sort_photos.py`) and a built-in `tkinter`/`ttk` desktop UI (`ui.py`).

For a full walkthrough of the design and trade-offs, see [article/sort-photos-by-event-with-ollama.md](article/sort-photos-by-event-with-ollama.md).

## Features

- Recursively scans one or more input folders for images (`.jpg`, `.jpeg`, `.png`, `.webp`, `.heic`, `.heif`, `.tiff`).
- Extracts EXIF timestamps and GPS coordinates using Pillow (with optional `pillow-heif` for HEIC/HEIF or `--use-exiftool`).
- Clusters photos into events by time gap (`--gap-hours`, default `12.0`) and GPS distance (`--gap-km`, default `25.0`).
- Samples up to `--max-samples` (default `4`) evenly spaced photos per cluster, resizes them in memory, and asks a local Ollama vision model for a short event name (or runs deterministically with `--no-ai`).
- Safe by default: `--mode copy` is the default, `--dry-run` previews planned folders without touching files, filename collisions are renamed rather than overwritten, and a `sort_manifest.json` audit log is written to the output directory.

## Install

Requires Python 3.10+ and `Pillow` (plus `pillow-heif` for Apple HEIC/HEIF photos):

```bash
python3 -m pip install -r requirements.txt
```

If you want AI-generated event names, install [Ollama](https://ollama.com/) and pull a local vision model:

```bash
ollama pull qwen2.5vl:3b
```

## CLI Usage

List the curated local Ollama vision models:

```bash
python3 sort_photos.py --list-models
```

Preview planned event folders without modifying any files:

```bash
python3 sort_photos.py \
  --input ~/Pictures/PhoneExport ~/Pictures/SDCard \
  --output ~/Pictures/SortedEvents \
  --model qwen2.5vl:3b \
  --dry-run
```

Run in safe copy mode:

```bash
python3 sort_photos.py \
  --input ~/Pictures/PhoneExport ~/Pictures/SDCard \
  --output ~/Pictures/SortedEvents \
  --model qwen2.5vl:3b \
  --mode copy
```

Run without Ollama using deterministic date/location-based names:

```bash
python3 sort_photos.py \
  --input ~/Pictures/PhoneExport \
  --output ~/Pictures/SortedEvents \
  --no-ai \
  --mode copy
```

### CLI Flags

| Flag | Description |
|---|---|
| `--input PATH [PATH ...]` | One or more input directories (or files) containing photos. |
| `--output PATH` | Destination root directory for sorted event folders. |
| `--no-recursive` | Only scan top-level files in each `--input` directory. |
| `--gap-hours FLOAT` | Hours between photos to start a new event cluster (default: `12.0`). |
| `--gap-km FLOAT` | Kilometers between GPS-tagged photos to start a new event cluster; `0` disables (default: `25.0`). |
| `--fallback-mtime` | Use file modification time when EXIF date is missing (otherwise grouped into `unknown-date`). |
| `--use-exiftool` | Prefer `exiftool` for metadata extraction when installed on `PATH`. |
| `--geocode` | Opt-in reverse geocoding of cluster GPS centroids via OpenStreetMap Nominatim (makes network requests). |
| `--model NAME` | Local Ollama vision model name (default: `qwen2.5vl:3b`). |
| `--ollama-url URL` | Base URL for local Ollama server (default: `http://localhost:11434`). |
| `--max-samples INT` | Max representative photos sent per cluster to Ollama (default: `4`). |
| `--no-ai` | Skip Ollama and generate deterministic date/location-based folder names. |
| `--mode {copy,move}` | Copy (safe default) or move photos into event folders. |
| `--dry-run` | Print planned event folders and file operations without modifying the filesystem. |
| `--manifest PATH` | Custom path for `sort_manifest.json` (defaults to `<output>/sort_manifest.json`). |
| `--no-auto-install` | Do not automatically install `pillow-heif` via `pip` when HEIC/HEIF photos are found. |
| `--list-models` | List recommended small local Ollama vision models and exit. |

## Desktop UI

Launch the built-in `tkinter`/`ttk` desktop interface (no extra UI dependencies):

```bash
python3 ui.py
```

The UI lets you add/remove input folders, choose an output folder, select a preset or custom Ollama model (or skip AI), tune gap thresholds, preview with Dry Run (enabled by default), and inspect live logs and event cluster summaries.

## Local Ollama Models

Run `python3 sort_photos.py --list-models` to see the built-in preset list (`qwen2.5vl:3b`, `qwen2.5vl:7b`, `llama3.2-vision:11b`, `llava:7b`, `moondream`). You can pass any other Ollama vision model with `--model <name>`.

## Privacy

- **Local-first:** EXIF parsing, clustering, and Ollama vision inference run locally on your machine.
- **No automatic network calls for photo data:** Photos are never uploaded to external services.
- **Opt-in geocoding only:** Reverse geocoding via OpenStreetMap Nominatim is off by default and only runs when `--geocode` is passed (sending only cluster GPS centroids, not photos).
- **Optional HEIC helper:** Pass `--no-auto-install` if you want to prevent automatic `pip` installation of `pillow-heif` when HEIC/HEIF files are encountered.

## Running Tests

```bash
python3 -m unittest -v
```

## License

MIT — see [LICENSE](LICENSE).

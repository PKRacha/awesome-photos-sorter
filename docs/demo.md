# Demo: sort photos by event, locally

Synthetic sample: 4 photos across two days (2026-11-14 and 2026-12-02), EXIF timestamps only, no AI naming.

```bash
python3 sort_photos.py --input ./in --output ./out --no-ai --dry-run
```

```text
Scanning input folders...
Found 4 photo(s). Extracting metadata...
Grouped into 2 event cluster(s).
  [DRY-RUN] 2026-11_14_event (2 photo(s))
  [DRY-RUN] 2026-12_02_event (2 photo(s))
Dry run complete. No files were modified.
```

```bash
python3 sort_photos.py --input ./in --output ./out --no-ai --mode copy
```

```text
  [COPY] 2026-11_14_event (2 photo(s))
  [COPY] 2026-12_02_event (2 photo(s))
Done. Manifest written to: ./out/sort_manifest.json
```

Result:

```text
out/
  2026-11_14_event/IMG_001.jpg, IMG_002.jpg
  2026-12_02_event/IMG_003.jpg, IMG_004.jpg
  sort_manifest.json
```

With a local Ollama vision model (drop `--no-ai`), cluster folders get descriptive event names instead of date-based ones. Photos never leave the machine.

Full walkthrough: [article/sort-photos-by-event-with-ollama.md](../article/sort-photos-by-event-with-ollama.md) · Blog: https://pkracha.github.io/blog/sort-photos-by-event-with-ollama/

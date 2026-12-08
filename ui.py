#!/usr/bin/env python3
"""Desktop UI (tkinter + ttk) for the photo-event sorter."""

from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sort_photos as sp

PRESET_MODELS: list[str] = [item["name"] for item in sp.RECOMMENDED_MODELS]


def validate_and_build_config(
    input_dirs: list[str],
    output_dir: str,
    model: str,
    ollama_url: str,
    no_ai: bool,
    gap_hours: str,
    gap_km: str,
    mode: str,
    dry_run: bool,
    fallback_mtime: bool = False,
    geocode: bool = False,
    recursive: bool = True,
) -> sp.SortConfig:
    """Validate raw UI form values and return a SortConfig."""
    cleaned_inputs = [Path(p.strip()) for p in input_dirs if p and p.strip()]
    if not cleaned_inputs:
        raise ValueError("Please add at least one input folder.")
    for path in cleaned_inputs:
        if not path.exists():
            raise ValueError(f"Input folder does not exist: {path}")

    cleaned_output = output_dir.strip()
    if not cleaned_output:
        raise ValueError("Please choose an output folder.")

    try:
        parsed_gap_hours = float(gap_hours)
    except (TypeError, ValueError) as exc:
        raise ValueError("Gap hours must be a valid number.") from exc
    if parsed_gap_hours <= 0:
        raise ValueError("Gap hours must be greater than 0.")

    try:
        parsed_gap_km = float(gap_km)
    except (TypeError, ValueError) as exc:
        raise ValueError("Gap km must be a valid number.") from exc
    if parsed_gap_km < 0:
        raise ValueError("Gap km must be 0 or greater.")

    if mode not in ("copy", "move"):
        raise ValueError(f"Invalid mode: {mode}")

    cleaned_model = model.strip()
    cleaned_url = ollama_url.strip()
    if not no_ai:
        if not cleaned_model:
            raise ValueError("Please select or enter an Ollama model name, or enable --no-ai.")
        if not cleaned_url:
            raise ValueError("Please enter an Ollama URL, or enable --no-ai.")

    return sp.SortConfig(
        input_dirs=cleaned_inputs,
        output_dir=Path(cleaned_output),
        recursive=recursive,
        gap_hours=parsed_gap_hours,
        gap_km=parsed_gap_km,
        fallback_mtime=fallback_mtime,
        geocode=geocode,
        model=cleaned_model or sp.DEFAULT_MODEL,
        ollama_url=cleaned_url or sp.DEFAULT_OLLAMA_URL,
        no_ai=no_ai,
        mode=mode,
        dry_run=dry_run,
    )


def format_cluster_rows(manifest: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Format manifest cluster entries into (folder, photo_count, date_range) tuples."""
    rows: list[tuple[str, str, str]] = []
    for c in manifest.get("clusters", []):
        folder = str(c.get("folder_name", ""))
        count = str(c.get("photo_count", 0))
        start = c.get("start_time")
        end = c.get("end_time")
        if start and end:
            start_day = str(start)[:10]
            end_day = str(end)[:10]
            date_range = start_day if start_day == end_day else f"{start_day} to {end_day}"
        elif start:
            date_range = str(start)[:10]
        else:
            date_range = "Unknown date"
        rows.append((folder, count, date_range))
    return rows


class SortWorker:
    """Runs sort_photos.run_sort on a background thread and emits events to a queue."""

    def __init__(self, config: sp.SortConfig, event_queue: queue.Queue[tuple[str, Any]]) -> None:
        self.config = config
        self.event_queue = event_queue
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        try:
            manifest = sp.run_sort(
                self.config,
                progress_cb=lambda msg: self.event_queue.put(("log", msg)),
            )
            self.event_queue.put(("done", manifest))
        except Exception as exc:
            self.event_queue.put(("error", str(exc)))


class PhotoEventSorterApp(ttk.Frame):
    """Main tkinter/ttk window for sorting photos into event folders."""

    def __init__(self, master: tk.Tk) -> None:
        super().__init__(master, padding=14)
        self.master = master
        self.pack(fill="both", expand=True)

        self.input_dirs: list[str] = []
        self.event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.is_running = False

        self.output_var = tk.StringVar()
        self.model_var = tk.StringVar(value=sp.DEFAULT_MODEL)
        self.ollama_url_var = tk.StringVar(value=sp.DEFAULT_OLLAMA_URL)
        self.no_ai_var = tk.BooleanVar(value=False)
        self.gap_hours_var = tk.StringVar(value=str(sp.DEFAULT_GAP_HOURS))
        self.gap_km_var = tk.StringVar(value=str(sp.DEFAULT_GAP_KM))
        self.mode_var = tk.StringVar(value="copy")
        self.dry_run_var = tk.BooleanVar(value=True)
        self.fallback_mtime_var = tk.BooleanVar(value=False)
        self.geocode_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="Ready. Dry Run is enabled by default.")

        self._build_ui()

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)

        # Header
        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(
            header,
            text="Photo Event Sorter",
            font=("TkDefaultFont", 16, "bold"),
        ).pack(anchor="w")
        ttk.Label(
            header,
            text="Cluster photos by EXIF date & GPS, then name events locally with Ollama.",
        ).pack(anchor="w")

        # Input Folders
        in_frame = ttk.LabelFrame(self, text="Input Folders", padding=8)
        in_frame.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        in_frame.columnconfigure(0, weight=1)

        list_container = ttk.Frame(in_frame)
        list_container.grid(row=0, column=0, sticky="ew")
        list_container.columnconfigure(0, weight=1)

        self.input_listbox = tk.Listbox(list_container, height=4, selectmode=tk.EXTENDED)
        self.input_listbox.grid(row=0, column=0, sticky="ew")
        in_scroll = ttk.Scrollbar(list_container, orient="vertical", command=self.input_listbox.yview)
        in_scroll.grid(row=0, column=1, sticky="ns")
        self.input_listbox.configure(yscrollcommand=in_scroll.set)

        in_btns = ttk.Frame(in_frame)
        in_btns.grid(row=0, column=1, sticky="ns", padx=(8, 0))
        ttk.Button(in_btns, text="Add Folder...", command=self._add_input_folder).pack(
            fill="x", pady=(0, 4)
        )
        ttk.Button(in_btns, text="Remove Selected", command=self._remove_selected_inputs).pack(
            fill="x", pady=(0, 4)
        )
        ttk.Button(in_btns, text="Clear All", command=self._clear_inputs).pack(fill="x")

        # Output Folder
        out_frame = ttk.LabelFrame(self, text="Output Folder", padding=8)
        out_frame.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        out_frame.columnconfigure(0, weight=1)

        ttk.Entry(out_frame, textvariable=self.output_var).grid(row=0, column=0, sticky="ew")
        ttk.Button(out_frame, text="Browse...", command=self._choose_output_folder).grid(
            row=0, column=1, padx=(8, 0)
        )

        # Settings Grid (AI + Clustering/Safety side by side)
        settings = ttk.Frame(self)
        settings.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        settings.columnconfigure(0, weight=1)
        settings.columnconfigure(1, weight=1)

        ai_frame = ttk.LabelFrame(settings, text="Local AI (Ollama)", padding=8)
        ai_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        ai_frame.columnconfigure(1, weight=1)

        ttk.Label(ai_frame, text="Vision Model:").grid(row=0, column=0, sticky="w", pady=(0, 6))
        self.model_combo = ttk.Combobox(
            ai_frame,
            textvariable=self.model_var,
            values=PRESET_MODELS,
            state="normal",
        )
        self.model_combo.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=(0, 6))

        ttk.Label(ai_frame, text="Ollama URL:").grid(row=1, column=0, sticky="w", pady=(0, 6))
        self.url_entry = ttk.Entry(ai_frame, textvariable=self.ollama_url_var)
        self.url_entry.grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=(0, 6))

        ttk.Checkbutton(
            ai_frame,
            text="Skip AI (--no-ai deterministic names)",
            variable=self.no_ai_var,
            command=self._toggle_ai_fields,
        ).grid(row=2, column=0, columnspan=2, sticky="w")

        opt_frame = ttk.LabelFrame(settings, text="Clustering & Safety", padding=8)
        opt_frame.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        opt_frame.columnconfigure(1, weight=1)
        opt_frame.columnconfigure(3, weight=1)

        ttk.Label(opt_frame, text="Gap Hours:").grid(row=0, column=0, sticky="w", pady=(0, 6))
        ttk.Entry(opt_frame, textvariable=self.gap_hours_var, width=8).grid(
            row=0, column=1, sticky="w", padx=(6, 12), pady=(0, 6)
        )
        ttk.Label(opt_frame, text="Gap km:").grid(row=0, column=2, sticky="w", pady=(0, 6))
        ttk.Entry(opt_frame, textvariable=self.gap_km_var, width=8).grid(
            row=0, column=3, sticky="w", padx=(6, 0), pady=(0, 6)
        )

        mode_row = ttk.Frame(opt_frame)
        mode_row.grid(row=1, column=0, columnspan=4, sticky="w", pady=(0, 6))
        ttk.Label(mode_row, text="Mode:").pack(side="left", padx=(0, 8))
        ttk.Radiobutton(
            mode_row, text="Copy (safe default)", variable=self.mode_var, value="copy"
        ).pack(side="left", padx=(0, 12))
        ttk.Radiobutton(mode_row, text="Move", variable=self.mode_var, value="move").pack(
            side="left"
        )

        flags_row = ttk.Frame(opt_frame)
        flags_row.grid(row=2, column=0, columnspan=4, sticky="w")
        ttk.Checkbutton(
            flags_row, text="Dry Run (preview only)", variable=self.dry_run_var
        ).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(
            flags_row, text="Fallback mtime", variable=self.fallback_mtime_var
        ).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(
            flags_row, text="Geocode GPS", variable=self.geocode_var
        ).pack(side="left")

        # Action Bar
        action_bar = ttk.Frame(self)
        action_bar.grid(row=4, column=0, sticky="ew", pady=(0, 8))
        action_bar.columnconfigure(1, weight=1)

        self.run_button = ttk.Button(action_bar, text="Run Sort", command=self._start_sort)
        self.run_button.grid(row=0, column=0, padx=(0, 10))

        self.progress = ttk.Progressbar(action_bar, mode="indeterminate")
        self.progress.grid(row=0, column=1, sticky="ew", padx=(0, 10))

        ttk.Label(action_bar, textvariable=self.status_var).grid(row=0, column=2, sticky="e")

        # Results: Cluster Summary + Live Log
        results = ttk.PanedWindow(self, orient="vertical")
        results.grid(row=5, column=0, sticky="nsew")
        self.rowconfigure(5, weight=1)

        tree_frame = ttk.LabelFrame(results, text="Event Clusters (YYYY-MM_<event_name>)", padding=6)
        tree_frame.columnconfigure(0, weight=1)
        tree_frame.rowconfigure(0, weight=1)

        self.cluster_tree = ttk.Treeview(
            tree_frame,
            columns=("folder", "photos", "dates"),
            show="headings",
            height=6,
        )
        self.cluster_tree.heading("folder", text="Event Folder")
        self.cluster_tree.heading("photos", text="Photos")
        self.cluster_tree.heading("dates", text="Date Range")
        self.cluster_tree.column("folder", width=320, anchor="w")
        self.cluster_tree.column("photos", width=80, anchor="center")
        self.cluster_tree.column("dates", width=200, anchor="w")
        self.cluster_tree.grid(row=0, column=0, sticky="nsew")

        tree_scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.cluster_tree.yview)
        tree_scroll.grid(row=0, column=1, sticky="ns")
        self.cluster_tree.configure(yscrollcommand=tree_scroll.set)
        results.add(tree_frame, weight=1)

        log_frame = ttk.LabelFrame(results, text="Progress Log", padding=6)
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)

        self.log_text = tk.Text(log_frame, height=8, wrap="word", state="disabled")
        self.log_text.grid(row=0, column=0, sticky="nsew")
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        log_scroll.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=log_scroll.set)
        results.add(log_frame, weight=1)

    def _toggle_ai_fields(self) -> None:
        state = "disabled" if self.no_ai_var.get() else "normal"
        self.model_combo.configure(state=state)
        self.url_entry.configure(state=state)

    def _add_input_folder(self) -> None:
        chosen = filedialog.askdirectory(title="Select Photo Input Folder")
        if chosen and chosen not in self.input_dirs:
            self.input_dirs.append(chosen)
            self.input_listbox.insert(tk.END, chosen)

    def _remove_selected_inputs(self) -> None:
        selected = list(self.input_listbox.curselection())
        for idx in reversed(selected):
            self.input_listbox.delete(idx)
            del self.input_dirs[idx]

    def _clear_inputs(self) -> None:
        self.input_dirs.clear()
        self.input_listbox.delete(0, tk.END)

    def _choose_output_folder(self) -> None:
        chosen = filedialog.askdirectory(title="Select Output Folder")
        if chosen:
            self.output_var.set(chosen)

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert(tk.END, text + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state="disabled")

    def _clear_results(self) -> None:
        for item in self.cluster_tree.get_children():
            self.cluster_tree.delete(item)
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state="disabled")

    def _start_sort(self) -> None:
        if self.is_running:
            return
        try:
            config = validate_and_build_config(
                input_dirs=self.input_dirs,
                output_dir=self.output_var.get(),
                model=self.model_var.get(),
                ollama_url=self.ollama_url_var.get(),
                no_ai=self.no_ai_var.get(),
                gap_hours=self.gap_hours_var.get(),
                gap_km=self.gap_km_var.get(),
                mode=self.mode_var.get(),
                dry_run=self.dry_run_var.get(),
                fallback_mtime=self.fallback_mtime_var.get(),
                geocode=self.geocode_var.get(),
            )
        except ValueError as exc:
            messagebox.showerror("Invalid Configuration", str(exc))
            return

        self._clear_results()
        self.is_running = True
        self.run_button.configure(state="disabled")
        self.progress.start(12)
        self.status_var.set("Running...")

        worker = SortWorker(config, self.event_queue)
        worker.start()
        self.after(100, self._poll_queue)

    def _poll_queue(self) -> None:
        finished = False
        while True:
            try:
                kind, payload = self.event_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "log":
                self._append_log(str(payload))
            elif kind == "done":
                finished = True
                self._on_finished(payload)
            elif kind == "error":
                finished = True
                self._on_error(str(payload))

        if not finished:
            self.after(100, self._poll_queue)

    def _on_finished(self, manifest: dict[str, Any]) -> None:
        self.is_running = False
        self.progress.stop()
        self.run_button.configure(state="normal")

        for row in format_cluster_rows(manifest):
            self.cluster_tree.insert("", tk.END, values=row)

        total_photos = manifest.get("total_photos", 0)
        total_clusters = manifest.get("total_clusters", 0)
        mode_tag = "Dry run" if manifest.get("dry_run") else manifest.get("mode", "copy").title()
        self.status_var.set(
            f"{mode_tag} complete: {total_photos} photo(s) in {total_clusters} cluster(s)."
        )

    def _on_error(self, message: str) -> None:
        self.is_running = False
        self.progress.stop()
        self.run_button.configure(state="normal")
        self.status_var.set("Error occurred.")
        self._append_log(f"ERROR: {message}")
        messagebox.showerror("Sort Failed", message)


def launch_ui() -> None:
    root = tk.Tk()
    root.title("Photo Event Sorter")
    root.geometry("820x680")
    root.minsize(720, 580)
    PhotoEventSorterApp(root)
    root.mainloop()


if __name__ == "__main__":
    launch_ui()

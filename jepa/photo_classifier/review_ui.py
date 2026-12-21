#!/usr/bin/env python3
"""
Fast Keyboard Photo Review & Move UI (for ~/Pictures/sorted/review_ambiguous)
=============================================================================
Fly through ambiguous photos at 1–2 photos/sec with single-key shortcuts:
  [1] or [h]  -> Move to `human/`
  [2] or [d]  -> Move to `document_text/`
  [3] or [o]  -> Move to `other/`
  [s] / Space -> Skip (keep in review_ambiguous/)
  [z] / Bksp  -> Undo last move
  [q] / Esc   -> Quit (resume anytime; progress is saved on disk)

Also maintains a compact hard-link copy of your verified photos in
`<sorted_root>/_verified_for_finetune/{human,document_text,other}` so you can
fine-tune the 5.5M classifier on ONLY your verified corrections in ~15 seconds!

Usage:
    .venv/bin/python jepa/photo_classifier/review_ui.py
    .venv/bin/python jepa/photo_classifier/review_ui.py --sorted-root ~/Pictures/sorted
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import tkinter as tk
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageOps, ImageTk

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"}
CLASSES = ["human", "document_text", "other"]


def load_ambiguous_csv(csv_path: Path) -> Dict[str, Dict[str, str]]:
    meta: Dict[str, Dict[str, str]] = {}
    if not csv_path.is_file():
        return meta
    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                meta[row.get("file", "")] = row
    except Exception:
        pass
    return meta


class PhotoReviewApp:
    def __init__(self, root: tk.Tk, sorted_root: Path, review_dir: Path):
        self.root = root
        self.sorted_root = sorted_root
        self.review_dir = review_dir
        self.verified_dir = sorted_root / "_verified_for_finetune"

        for c in CLASSES:
            (self.sorted_root / c).mkdir(parents=True, exist_ok=True)
            (self.verified_dir / c).mkdir(parents=True, exist_ok=True)

        self.csv_meta = load_ambiguous_csv(self.review_dir / "ambiguous_log.csv")
        self.files: List[Path] = sorted(
            [p for p in self.review_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        )
        self.idx = 0
        self.history: List[Tuple[Path, Path, Optional[Path], int]] = []  # (src, dst, hardlink, old_idx)
        self.session_counts = {c: 0 for c in CLASSES}
        self._photo_ref = None

        self.root.title("Photo Review & Verify — 5.5M Classifier")
        self.root.configure(bg="#141820")
        self.root.geometry("980x760")

        # Header bar
        self.hdr_var = tk.StringVar(value="Loading...")
        tk.Label(
            root, textvariable=self.hdr_var, bg="#1b2130", fg="#e8edf5",
            font=("SF Pro Text", 13, "bold"), anchor="w", padx=14, pady=8,
        ).pack(fill="x")

        # Sub-header with model prediction info
        self.info_var = tk.StringVar(value="")
        tk.Label(
            root, textvariable=self.info_var, bg="#141820", fg="#8fa0b8",
            font=("Menlo", 11), anchor="w", padx=14, pady=4,
        ).pack(fill="x")

        # Image canvas
        self.img_label = tk.Label(root, bg="#0d1016")
        self.img_label.pack(expand=True, fill="both", padx=14, pady=8)

        # Action buttons bar
        btn_frame = tk.Frame(root, bg="#141820", pady=10)
        btn_frame.pack(fill="x", padx=14)

        def make_btn(text, bg, cmd):
            # Use clickable tk.Label instead of tk.Button because macOS Aqua ignores bg on tk.Button
            b = tk.Label(
                btn_frame, text=text, bg=bg, fg="#ffffff",
                font=("SF Pro Text", 13, "bold"),
                padx=14, pady=10, cursor="hand2",
                relief="flat", bd=0,
            )
            b.bind("<Button-1>", lambda _e: cmd())
            b.pack(side="left", padx=6, expand=True, fill="x")
            return b

        make_btn("[1] Human (H)", "#2563eb", lambda: self.move_current("human"))
        make_btn("[2] Document / Text (D)", "#059669", lambda: self.move_current("document_text"))
        make_btn("[3] Other (O)", "#7c3aed", lambda: self.move_current("other"))
        make_btn("[S] Skip", "#475569", self.skip_current)
        make_btn("[Z] Undo", "#b45309", self.undo_last)

        # Footer shortcuts
        self.foot_var = tk.StringVar(
            value="Shortcuts: 1/H=Human  2/D=Document/Text  3/O=Other  S/Space=Skip  Z/Bksp=Undo  Q/Esc=Quit"
        )
        tk.Label(
            root, textvariable=self.foot_var, bg="#1b2130", fg="#94a3b8",
            font=("SF Pro Text", 11), pady=6,
        ).pack(fill="x")

        # Key bindings
        for k in ("1", "h", "H"):
            root.bind(k, lambda _e: self.move_current("human"))
        for k in ("2", "d", "D"):
            root.bind(k, lambda _e: self.move_current("document_text"))
        for k in ("3", "o", "O"):
            root.bind(k, lambda _e: self.move_current("other"))
        for k in ("s", "S", "<space>", "<Right>"):
            root.bind(k, lambda _e: self.skip_current())
        for k in ("z", "Z", "<BackSpace>", "<Left>"):
            root.bind(k, lambda _e: self.undo_last())
        for k in ("q", "Q", "<Escape>"):
            root.bind(k, lambda _e: self.on_quit())

        root.protocol("WM_DELETE_WINDOW", self.on_quit)
        self.show_current()

    def show_current(self) -> None:
        while self.idx < len(self.files) and not self.files[self.idx].exists():
            self.idx += 1

        total = len(self.files)
        done_sess = sum(self.session_counts.values())
        if self.idx >= total:
            self.hdr_var.set(f"All done! Reviewed {done_sess} photos this session.")
            self.info_var.set(
                f"To fine-tune on your verified photos:\n"
                f".venv/bin/python jepa/photo_classifier/finetune_corrections.py {self.verified_dir} --replace-default"
            )
            self.img_label.config(image="", text="No more photos to review!", fg="#7cffb2", font=("SF Pro Text", 18, "bold"))
            return

        p = self.files[self.idx]
        row = self.csv_meta.get(p.name, {})
        self.hdr_var.set(
            f"[{self.idx + 1} / {total}]  {p.name}   |   Session moved: "
            f"H={self.session_counts['human']}  D={self.session_counts['document_text']}  O={self.session_counts['other']}"
        )
        if row:
            self.info_var.set(
                f"Was in: {row.get('orig_folder', '?')}  |  "
                f"Full-view: {row.get('full_pred', '?')} ({float(row.get('full_conf', 0))*100:.0f}%, margin={float(row.get('full_margin', 0))*100:.0f}%)  |  "
                f"3-Crop: {row.get('mc_pred', '?')} ({float(row.get('mc_conf', 0))*100:.0f}%)"
            )
        else:
            self.info_var.set(f"File: {p}")

        try:
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            im.thumbnail((920, 560), Image.BICUBIC)
            photo = ImageTk.PhotoImage(im)
            self._photo_ref = photo
            self.img_label.config(image=photo, text="")
        except Exception as exc:
            self.img_label.config(image="", text=f"Cannot open image: {exc}", fg="#f87171")

    def move_current(self, target_cls: str) -> None:
        if self.idx >= len(self.files):
            return
        src = self.files[self.idx]
        if not src.exists():
            self.idx += 1
            self.show_current()
            return

        dst = self.sorted_root / target_cls / src.name
        if dst.exists():
            dst = self.sorted_root / target_cls / f"rev_{int(os.path.getmtime(src))}_{src.name}"
        shutil.move(str(src), str(dst))

        # Also create a zero-space hardlink in `_verified_for_finetune/<target_cls>/` for fast fine-tuning
        hl = self.verified_dir / target_cls / dst.name
        try:
            if not hl.exists():
                os.link(str(dst), str(hl))
        except Exception:
            hl = None

        self.history.append((src, dst, hl, self.idx))
        self.session_counts[target_cls] += 1
        self.idx += 1
        self.show_current()

    def skip_current(self) -> None:
        if self.idx < len(self.files):
            self.idx += 1
            self.show_current()

    def undo_last(self) -> None:
        if not self.history:
            return
        src, dst, hl, old_idx = self.history.pop()
        cls_name = dst.parent.name
        if dst.exists():
            shutil.move(str(dst), str(src))
        if hl and hl.exists():
            try:
                hl.unlink()
            except Exception:
                pass
        if cls_name in self.session_counts:
            self.session_counts[cls_name] = max(0, self.session_counts[cls_name] - 1)
        self.idx = old_idx
        self.show_current()

    def on_quit(self) -> None:
        done = sum(self.session_counts.values())
        print(f"[review-ui] Session complete: moved {done} photos ({self.session_counts})")
        if done > 0:
            print(
                f"[review-ui] Verified batch ready for fast on-device fine-tuning:\n"
                f"  .venv/bin/python jepa/photo_classifier/finetune_corrections.py {self.verified_dir} --replace-default"
            )
        self.root.destroy()


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast keyboard UI to review & move ambiguous photos")
    ap.add_argument("--sorted-root", default="~/Pictures/sorted", help="Root sorted directory (default: ~/Pictures/sorted)")
    ap.add_argument("--review-dir", default=None, help="Directory of photos to review (default: <sorted-root>/review_ambiguous)")
    args = ap.parse_args()

    sorted_root = Path(args.sorted_root).expanduser()
    review_dir = Path(args.review_dir).expanduser() if args.review_dir else (sorted_root / "review_ambiguous")
    if not review_dir.is_dir():
        print(f"[error] Review directory not found: {review_dir}")
        sys.exit(1)

    root = tk.Tk()
    PhotoReviewApp(root, sorted_root, review_dir)
    root.mainloop()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Recognizable-Text Detector & Photo Library Rescanner (Apple Vision OCR)
=======================================================================
Uses Apple's native Vision framework (`vision_text_scan_bin`, compiled from
`vision_text_scan.swift`) with multilingual (`zh-Hans`, `en-US`) accurate OCR.

Core rule:
  If an image contains recognizable text (Chinese/CJK phrases, English/Latin
  words, or structured numbers/lines above noise filters), classify it as
  `document_text`.

Usage:
    # Preview (dry-run) rescan of ~/Pictures/sorted (human, other, review_ambiguous)
    .venv/bin/python jepa/photo_classifier/ocr_text_detector.py ~/Pictures/sorted --dry-run

    # Rescan ~/Pictures (skips *.photoslibrary, _verified_for_finetune, document_text)
    # and move all images with recognizable text into ~/Pictures/sorted/document_text
    .venv/bin/python jepa/photo_classifier/ocr_text_detector.py ~/Pictures --dest ~/Pictures/sorted/document_text --move

    # Undo a previous rescan run using its CSV log
    .venv/bin/python jepa/photo_classifier/ocr_text_detector.py --undo-log ~/Pictures/sorted/ocr_rescan_log.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"}
THIS_DIR = Path(__file__).resolve().parent
SWIFT_SRC = THIS_DIR / "vision_text_scan.swift"
OCR_BIN = THIS_DIR / "vision_text_scan_bin"

# Unicode ranges for CJK (Chinese / Japanese / Korean)
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_DIGIT_TOKEN_RE = re.compile(r"\d{2,}")


def ensure_ocr_binary() -> Path:
    """Ensure the native Swift Vision OCR binary is compiled and up to date."""
    if OCR_BIN.exists() and (not SWIFT_SRC.exists() or OCR_BIN.stat().st_mtime >= SWIFT_SRC.stat().st_mtime):
        return OCR_BIN
    if not SWIFT_SRC.exists():
        raise FileNotFoundError(f"Missing Swift source: {SWIFT_SRC}")
    subprocess.run(
        ["swiftc", "-O", str(SWIFT_SRC), "-o", str(OCR_BIN)],
        check=True,
    )
    return OCR_BIN


def analyze_ocr_lines(
    lines: List[Dict[str, Any]],
    min_conf: float = 0.25,
    min_cjk_chars: int = 4,
    min_latin_words: int = 2,
    min_latin_chars: int = 8,
    min_num_alnum: int = 8,
) -> Tuple[bool, Dict[str, Any]]:
    """Decide whether Apple Vision OCR output represents recognizable text.

    Filters out low-confidence texture hallucinations and stray 1-char noise
    (e.g., isolated 'I', '1', 'O', circled symbols) while catching Chinese/CJK
    captions, signs, screenshots, receipts, forms, memes, and English text.
    """
    valid_lines: List[Dict[str, Any]] = []
    cjk_total = 0
    cjk_high_conf = 0
    latin_words: List[str] = []
    latin_high_conf_words: List[str] = []
    digit_tokens: List[str] = []
    total_area = 0.0

    for item in lines:
        conf = float(item.get("conf", 0.0))
        text = str(item.get("text", "")).strip()
        if not text or conf < min_conf:
            continue

        cjk_chars = _CJK_RE.findall(text)
        l_words = _LATIN_WORD_RE.findall(text)
        d_tokens = _DIGIT_TOKEN_RE.findall(text)
        if not (cjk_chars or l_words or d_tokens):
            continue

        valid_lines.append(item)
        cjk_total += len(cjk_chars)
        if conf >= 0.45:
            cjk_high_conf += len(cjk_chars)
        latin_words.extend(l_words)
        if conf >= 0.45:
            latin_high_conf_words.extend(l_words)
        digit_tokens.extend(d_tokens)
        total_area += float(item.get("w", 0.0)) * float(item.get("h", 0.0))

    real_words_3 = [w for w in latin_words if len(w) >= 3]
    latin_char_count = sum(len(w) for w in latin_words)
    digit_char_count = sum(len(d) for d in digit_tokens)
    alnum_total = cjk_total + latin_char_count + digit_char_count

    reason = ""
    if cjk_total >= min_cjk_chars:
        reason = f"cjk({cjk_total})"
    elif cjk_high_conf >= 3:
        reason = f"cjk_hi({cjk_high_conf})"
    elif len(real_words_3) >= min_latin_words and latin_char_count >= min_latin_chars:
        reason = f"latin_words({len(real_words_3)},{latin_char_count}ch)"
    elif any(len(w) >= 6 for w in latin_high_conf_words):
        reason = f"latin_hi({max(len(w) for w in latin_high_conf_words)}ch)"
    elif len(valid_lines) >= 2 and alnum_total >= min_num_alnum:
        reason = f"multiline({len(valid_lines)}L,{alnum_total}ch)"

    sample = " | ".join(str(x.get("text", "")).strip() for x in valid_lines[:3])[:140]
    stats = {
        "has_text": bool(reason),
        "reason": reason,
        "num_lines": len(valid_lines),
        "cjk_chars": cjk_total,
        "latin_words": len(real_words_3),
        "alnum_chars": alnum_total,
        "area": round(total_area, 4),
        "sample": sample,
    }
    return bool(reason), stats


def _run_bin_chunk(
    ocr_bin: Path,
    chunk: List[Path],
    threads_per_proc: int,
    max_pixels: int,
) -> List[Dict[str, Any]]:
    proc = subprocess.run(
        [
            str(ocr_bin),
            "--list",
            "-",
            "--workers",
            str(threads_per_proc),
            "--max-pixels",
            str(max_pixels),
        ],
        input="\n".join(str(p) for p in chunk) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    out = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def scan_paths_ocr(
    paths: List[Path],
    n_procs: int = 6,
    threads_per_proc: int = 2,
    max_pixels: int = 768,
    chunk_size: int = 24,
    on_batch: Optional[Any] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run parallel Apple Vision OCR across `paths`, returning {path_str: raw_result}."""
    if not paths:
        return {}
    ocr_bin = ensure_ocr_binary()

    # For tiny batches, avoid multi-process overhead
    if len(paths) <= chunk_size:
        res = _run_bin_chunk(ocr_bin, paths, max(2, threads_per_proc), max_pixels)
        if on_batch:
            on_batch(res)
        return {r["path"]: r for r in res}

    chunks = [paths[i : i + chunk_size] for i in range(0, len(paths), chunk_size)]
    results: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=n_procs) as ex:
        futs = [
            ex.submit(_run_bin_chunk, ocr_bin, ch, threads_per_proc, max_pixels)
            for ch in chunks
        ]
        for fut in as_completed(futs):
            batch_res = fut.result()
            for r in batch_res:
                results[r["path"]] = r
            if on_batch:
                on_batch(batch_res)
    return results


def collect_rescan_images(
    root: Path,
    dest_dir: Path,
    skip_dirs: Tuple[str, ...] = ("_verified_for_finetune", "document_text"),
) -> List[Path]:
    """Collect images under `root` while skipping Apple Photos bundles & excluded dirs."""
    root = root.expanduser().resolve()
    dest_resolved = dest_dir.expanduser().resolve()
    found: List[Path] = []

    def _walk(cur: Path) -> None:
        try:
            entries = sorted(cur.iterdir())
        except PermissionError:
            return
        for p in entries:
            name = p.name
            if name.startswith("."):
                continue
            if p.is_dir():
                if name.endswith(".photoslibrary") or name.endswith(".migratedphotolibrary"):
                    continue
                if name in skip_dirs:
                    continue
                if p.resolve() == dest_resolved:
                    continue
                _walk(p)
            elif p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                found.append(p)

    if root.is_file():
        return [root]
    _walk(root)
    return found


def safe_move(src: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst = dest_dir / src.name
    if dst.exists():
        stem, suf = src.stem, src.suffix
        parent_tag = src.parent.name
        dst = dest_dir / f"{stem}_from_{parent_tag}{suf}"
        k = 2
        while dst.exists():
            dst = dest_dir / f"{stem}_from_{parent_tag}_{k}{suf}"
            k += 1
    shutil.move(str(src), str(dst))
    return dst


def undo_from_log(log_path: Path) -> None:
    log_path = log_path.expanduser()
    if not log_path.exists():
        print(f"[undo] Log not found: {log_path}")
        return
    restored = 0
    skipped = 0
    with log_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in reversed(rows):
        src = Path(r["src_path"])
        dst = Path(r["dst_path"])
        if dst.exists() and not src.exists():
            src.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dst), str(src))
            restored += 1
        else:
            skipped += 1
    print(f"[undo] Restored {restored} files (skipped {skipped}) from {log_path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Rescan photos with Apple Vision OCR; move images with recognizable text to document_text/"
    )
    ap.add_argument("root", nargs="?", default="~/Pictures", help="Root folder to scan (default: ~/Pictures)")
    ap.add_argument("--dest", default="~/Pictures/sorted/document_text", help="Destination folder for document_text")
    ap.add_argument("--move", action="store_true", help="Move matching images into --dest (default is dry-run unless --move is passed)")
    ap.add_argument("--dry-run", action="store_true", help="Scan and report without moving any files")
    ap.add_argument("--procs", type=int, default=6, help="Parallel Vision OCR worker processes (default: 6)")
    ap.add_argument("--threads", type=int, default=2, help="Threads per worker process (default: 2)")
    ap.add_argument("--max-pixels", type=int, default=768, help="Max image edge for OCR speed (default: 768)")
    ap.add_argument("--min-cjk", type=int, default=4, help="Min CJK chars to classify as document (default: 4)")
    ap.add_argument("--min-words", type=int, default=2, help="Min Latin words (len>=3) to classify as document (default: 2)")
    ap.add_argument("--log", default="~/Pictures/sorted/ocr_rescan_log.csv", help="CSV audit/undo log path")
    ap.add_argument("--undo-log", default=None, help="Undo all moves recorded in the given CSV log")
    args = ap.parse_args()

    if args.undo_log:
        undo_from_log(Path(args.undo_log))
        return

    do_move = args.move and not args.dry_run
    root = Path(args.root).expanduser()
    dest = Path(args.dest).expanduser()
    log_path = Path(args.log).expanduser()

    ensure_ocr_binary()
    imgs = collect_rescan_images(root, dest)
    by_folder = Counter(p.parent.name for p in imgs)
    print(
        f"[ocr-rescan] Found {len(imgs)} non-document images under {root} "
        f"| folders={dict(by_folder)} | mode={'MOVE -> ' + str(dest) if do_move else 'DRY-RUN'}",
        flush=True,
    )
    if not imgs:
        return

    t0 = time.perf_counter()
    done = 0
    matched_by_folder = Counter()
    total_matched = 0
    log_rows: List[Dict[str, Any]] = []

    def handle_batch(batch_res: List[Dict[str, Any]]) -> None:
        nonlocal done, total_matched
        for r in batch_res:
            done += 1
            p = Path(r["path"])
            has_txt, st = analyze_ocr_lines(
                r.get("lines", []),
                min_cjk_chars=args.min_cjk,
                min_latin_words=args.min_words,
            )
            if has_txt:
                total_matched += 1
                folder_name = p.parent.name
                matched_by_folder[folder_name] += 1
                dst_path = dest / p.name
                if do_move and p.exists():
                    dst_path = safe_move(p, dest)
                log_rows.append({
                    "src_path": str(p),
                    "dst_path": str(dst_path),
                    "orig_folder": folder_name,
                    "reason": st["reason"],
                    "num_lines": st["num_lines"],
                    "cjk_chars": st["cjk_chars"],
                    "latin_words": st["latin_words"],
                    "sample_text": st["sample"],
                    "moved": 1 if do_move else 0,
                })
        if done % 192 == 0 or done == len(imgs):
            el = time.perf_counter() - t0
            rate = done / max(el, 0.1)
            eta = (len(imgs) - done) / max(rate, 0.1)
            print(
                f"[ocr-rescan] {done}/{len(imgs)} ({done/len(imgs)*100:5.1f}%) "
                f"| text_hits={total_matched} {dict(matched_by_folder)} "
                f"| {rate:.2f} img/s | ETA {eta:.0f}s",
                flush=True,
            )

    scan_paths_ocr(
        imgs,
        n_procs=args.procs,
        threads_per_proc=args.threads,
        max_pixels=args.max_pixels,
        chunk_size=24,
        on_batch=handle_batch,
    )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "src_path", "dst_path", "orig_folder", "reason",
        "num_lines", "cjk_chars", "latin_words", "sample_text", "moved",
    ]
    with log_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(log_rows)

    el = time.perf_counter() - t0
    print(
        f"\n[ocr-rescan] DONE in {el:.1f}s ({len(imgs)/max(el,0.1):.2f} img/s) "
        f"| scanned={len(imgs)} | recognizable_text={total_matched} {dict(matched_by_folder)} "
        f"| log={log_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()

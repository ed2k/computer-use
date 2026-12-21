#!/usr/bin/env python3
"""
Local Offline 5.5M Photo Classifier & Sorter (human / document_text / other)
============================================================================
Loads our ~6.0 MB offline `Q8_0` GGUF (`photo-classifier-5m-sadl-q8_0.gguf`)
in ~0.3s on CPU (~30 ms/photo, ~30 photos/sec) and classifies or sorts photos
into 3 categories:
  - `human`         (people, portraits, selfies, groups)
  - `document_text` (receipts, documents, forms, screenshots, text/numbers)
  - `other`         (landscapes, pets, food, objects)

Usage:
    # Classify a single photo
    .venv/bin/python jepa/photo_classifier/classify_photos.py path/to/photo.jpg

    # Classify an entire folder (prints summary table, read-only)
    .venv/bin/python jepa/photo_classifier/classify_photos.py ~/Pictures/my_album

    # Sort photos into human/ document_text/ other/ subfolders (copy by default)
    .venv/bin/python jepa/photo_classifier/classify_photos.py ~/Pictures/my_album --sort-into ~/Pictures/sorted

    # Move instead of copy (or add --dry-run to preview first)
    .venv/bin/python jepa/photo_classifier/classify_photos.py ~/Pictures/my_album --sort-into ~/Pictures/sorted --move --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from gguf import GGUFReader
from jepa.gguf_loader import _dequantize_tensor, _read_kv_str
from jepa.photo_classifier.ocr_text_detector import analyze_ocr_lines, scan_paths_ocr

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class PhotoClassifier5M(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.encoder = timm.create_model(
            "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
            pretrained=False,
            num_classes=0,
            global_pool="",
            dynamic_img_size=False,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(192),
            nn.Dropout(0.0),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder.forward_features(x)
        h = 0.5 * feats[:, 0, :] + 0.5 * feats[:, 1:, :].mean(dim=1)
        return self.head(h)


def load_photo_classifier_gguf(
    gguf_path: str | Path,
    device: torch.device = torch.device("cpu"),
) -> Tuple[PhotoClassifier5M, List[str], Dict]:
    reader = GGUFReader(str(gguf_path), mode="r")
    classes = json.loads(_read_kv_str(reader, "photo_clf.classes_json") or '["human", "document_text", "other"]')
    metrics = json.loads(_read_kv_str(reader, "photo_clf.metrics_json") or "{}")
    shapes = json.loads(_read_kv_str(reader, "photo_clf.tensor_shapes_json") or "{}")

    model = PhotoClassifier5M(num_classes=len(classes))
    sd = {t.name: _dequantize_tensor(t, shapes.get(t.name)) for t in reader.tensors}
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, classes, metrics


def preprocess_views(path: Path, multi_crop: bool = True) -> List[torch.Tensor]:
    """Return [full_224] or [full_224, crop1, crop2, crop3] (3 overlapping square crops along the long axis)."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size

    def _to_t(img: Image.Image) -> torch.Tensor:
        arr = np.array(img.resize((224, 224), Image.BICUBIC), dtype=np.float32)
        x = torch.from_numpy(arr).permute(2, 0, 1) / 255.0
        return (x - IMAGENET_MEAN) / IMAGENET_STD

    views = [_to_t(im)]
    if not multi_crop:
        return views

    if w > h * 1.15:
        # Landscape: left, center, right overlapping square crops (side = h)
        s = h
        xs = [0, (w - s) // 2, w - s]
        for x0 in xs:
            views.append(_to_t(im.crop((x0, 0, x0 + s, s))))
    elif h > w * 1.15:
        # Portrait: top, center, bottom overlapping square crops (side = w)
        s = w
        ys = [0, (h - s) // 2, h - s]
        for y0 in ys:
            views.append(_to_t(im.crop((0, y0, s, y0 + s))))
    else:
        # Near-square: 75% center crop + top-left + bottom-right for small subjects
        s = int(min(w, h) * 0.78)
        cx, cy = (w - s) // 2, (h - s) // 2
        views.append(_to_t(im.crop((cx, cy, cx + s, cy + s))))
        views.append(_to_t(im.crop((0, 0, s, s))))
        views.append(_to_t(im.crop((w - s, h - s, w, h))))
    return views


def collect_images(target: Path, recursive: bool = False) -> List[Path]:
    if target.is_file():
        return [target]
    it = target.rglob("*") if recursive else target.glob("*")
    return sorted([p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="Offline 5.5M Photo Classifier & Sorter (human / document_text / other)")
    ap.add_argument("path", help="Path to a single photo or a folder of photos")
    ap.add_argument("--recursive", action="store_true", help="Scan subfolders recursively")
    ap.add_argument("--batch-size", type=int, default=16, help="CPU batch size (default: 16)")
    ap.add_argument("--sort-into", default=None, help="Output directory to sort into human/ document_text/ other/")
    ap.add_argument("--move", action="store_true", help="Move files instead of copying when --sort-into is set")
    ap.add_argument("--dry-run", action="store_true", help="Preview --sort-into without modifying files")
    ap.add_argument("--single-crop", action="store_true", help="Disable 3-crop (left/center/right) TTA for faster single-view inference")
    ap.add_argument("--presence-thresh", type=float, default=0.50, help="Max-crop probability threshold for human/document_text (default: 0.50)")
    ap.add_argument("--ambiguous-dir", default=None, help="Move ambiguous/low-confidence photos into this folder (fast 2-stage triage)")
    ap.add_argument("--min-conf", type=float, default=0.72, help="Min top-1 confidence to NOT be flagged ambiguous (default: 0.72)")
    ap.add_argument("--min-margin", type=float, default=0.30, help="Min (top1 - top2) probability margin to NOT be flagged ambiguous (default: 0.30)")
    ap.add_argument("--quiet", action="store_true", help="Only print progress & summary (recommended for large folders)")
    ap.add_argument(
        "--no-ocr-doc-rule",
        action="store_true",
        help="Disable Apple Vision OCR rule (default ON: any image with recognizable text is classified as document_text)",
    )
    ap.add_argument(
        "--gguf",
        default=str(REPO_ROOT / "jepa" / "checkpoints" / "photo_clf_5m" / "photo-classifier-5m-sadl-q8_0.gguf"),
    )
    args = ap.parse_args()

    dev = torch.device("cpu")
    t0 = time.perf_counter()
    model, classes, metrics = load_photo_classifier_gguf(args.gguf, device=dev)
    print(
        f"[photo-clf] Loaded {Path(args.gguf).name} in {(time.perf_counter()-t0)*1e3:.0f} ms "
        f"| classes={classes} | val_acc={metrics.get('best_val_acc', 0)*100:.1f}%"
    )

    imgs = collect_images(Path(args.path).expanduser(), recursive=args.recursive)
    if args.ambiguous_dir:
        amb_resolved = Path(args.ambiguous_dir).expanduser().resolve()
        imgs = [p for p in imgs if amb_resolved not in p.resolve().parents]
    if not imgs:
        print(f"[photo-clf] No images found at {args.path}")
        return

    counts = Counter()
    t_run = time.perf_counter()

    # Fast 2-stage triage mode for large folders (--ambiguous-dir)
    if args.ambiguous_dir:
        amb_dir = Path(args.ambiguous_dir).expanduser()
        if not args.dry_run:
            amb_dir.mkdir(parents=True, exist_ok=True)
        n_total = len(imgs)
        n_moved = 0
        n_rechecked = 0
        log_rows = ["file,orig_folder,full_pred,full_conf,full_margin,mc_pred,mc_conf,moved\n"]
        print(
            f"[triage] Scanning {n_total} photos (Pass 1 fast full-view -> Pass 2 3-crop TTA on uncertain) "
            f"| min_conf={args.min_conf}, min_margin={args.min_margin}, dry_run={args.dry_run}",
            flush=True,
        )
        for s in range(0, n_total, args.batch_size):
            batch_paths = imgs[s : s + args.batch_size]
            xs, valid_paths = [], []
            for p in batch_paths:
                try:
                    xs.append(preprocess_views(p, multi_crop=False)[0])
                    valid_paths.append(p)
                except Exception:
                    pass
            if not xs:
                continue
            probs = F.softmax(model(torch.stack(xs).to(dev)), dim=-1).cpu()
            for p, pr in zip(valid_paths, probs):
                top2 = torch.topk(pr, 2)
                idx1 = int(top2.indices[0].item())
                c1, c2 = float(top2.values[0].item()), float(top2.values[1].item())
                margin = c1 - c2
                full_lbl = classes[idx1]
                counts[full_lbl] += 1

                # Fast-accept super-confident photos; run 3-crop TTA on anything uncertain or mismatching folder!
                orig_folder = p.parent.name
                needs_recheck = (c1 < 0.85) or (margin < 0.55) or (orig_folder in classes and orig_folder != full_lbl)
                if not needs_recheck:
                    continue

                n_rechecked += 1
                vs = preprocess_views(p, multi_crop=True)
                vp = F.softmax(model(torch.stack(vs).to(dev)), dim=-1).cpu()
                max_p = vp.max(dim=0).values
                h_i = classes.index("human")
                d_i = classes.index("document_text")
                o_i = classes.index("other")
                p_h, p_d = float(max_p[h_i]), float(max_p[d_i])
                if p_h >= args.presence_thresh or p_d >= args.presence_thresh:
                    mc_idx = h_i if p_h >= p_d else d_i
                    mc_pr = vp[int(vp[:, mc_idx].argmax().item())]
                else:
                    mc_idx = o_i
                    mc_pr = vp.mean(dim=0)
                mc_lbl = classes[mc_idx]
                mc_conf = float(mc_pr[mc_idx].item())

                is_ambiguous = (
                    (c1 < args.min_conf)
                    or (margin < args.min_margin)
                    or (mc_lbl != full_lbl)
                    or (orig_folder in classes and orig_folder != mc_lbl)
                )
                if is_ambiguous:
                    n_moved += 1
                    dest = amb_dir / p.name
                    if dest.exists():
                        dest = amb_dir / f"{orig_folder}_{p.name}"
                    if not args.dry_run:
                        shutil.move(str(p), str(dest))
                    log_rows.append(f"{p.name},{orig_folder},{full_lbl},{c1:.3f},{margin:.3f},{mc_lbl},{mc_conf:.3f},1\n")
                    if not args.quiet:
                        print(f"  [AMBIGUOUS] {orig_folder}/{p.name} | full={full_lbl}({c1*100:.0f}%, m={margin*100:.0f}%) | 3crop={mc_lbl}({mc_conf*100:.0f}%)", flush=True)

            done = min(s + args.batch_size, n_total)
            if done % 512 == 0 or done == n_total:
                el = time.perf_counter() - t_run
                rate = done / max(el, 0.1)
                eta = (n_total - done) / max(rate, 0.1)
                print(
                    f"[triage] {done}/{n_total} ({done/n_total*100:5.1f}%) | rechecked={n_rechecked} | ambiguous_moved={n_moved} | {rate:.1f} img/s | ETA {eta:.0f}s",
                    flush=True,
                )

        if not args.dry_run:
            (amb_dir / "ambiguous_log.csv").write_text("".join(log_rows), encoding="utf-8")
        print(
            f"\n[triage] DONE in {time.perf_counter()-t_run:.1f}s | total={n_total} | rechecked={n_rechecked} | "
            f"moved_to_ambiguous={n_moved} -> {amb_dir}",
            flush=True,
        )
        return

    use_multi_crop = not args.single_crop
    use_ocr_rule = not args.no_ocr_doc_rule
    ocr_overrides = 0
    for s in range(0, len(imgs), args.batch_size):
        batch_paths = imgs[s : s + args.batch_size]
        all_views, slice_lens, valid_paths = [], [], []
        for p in batch_paths:
            try:
                vs = preprocess_views(p, multi_crop=use_multi_crop)
                all_views.extend(vs)
                slice_lens.append(len(vs))
                valid_paths.append(p)
            except Exception as exc:
                print(f"  [skip] {p.name}: {exc}")
        if not all_views:
            continue
        logits = model(torch.stack(all_views).to(dev))
        all_probs = F.softmax(logits, dim=-1).cpu()

        # First pass: neural predictions for this batch
        batch_preds = []
        offset = 0
        for p, vlen in zip(valid_paths, slice_lens):
            v_probs = all_probs[offset : offset + vlen]  # (V, 3)
            offset += vlen
            if vlen == 1:
                pr = v_probs[0]
                idx = int(pr.argmax().item())
            else:
                # Presence pooling across [full, left/top, center, right/bottom]:
                # if any crop strongly sees a human or document_text, pick the strongest presence class!
                max_p = v_probs.max(dim=0).values  # (3,)
                h_i = classes.index("human") if "human" in classes else 0
                d_i = classes.index("document_text") if "document_text" in classes else 1
                o_i = classes.index("other") if "other" in classes else 2
                p_h, p_d = float(max_p[h_i]), float(max_p[d_i])
                if p_h >= args.presence_thresh or p_d >= args.presence_thresh:
                    idx = h_i if p_h >= p_d else d_i
                    pr = v_probs[int(v_probs[:, idx].argmax().item())]
                else:
                    idx = o_i
                    pr = v_probs.mean(dim=0)
            batch_preds.append([p, classes[idx], float(pr[idx].item()), pr, ""])

        # Second pass: recognizable-text OCR override on non-document predictions
        if use_ocr_rule and "document_text" in classes:
            non_doc = [bp for bp in batch_preds if bp[1] != "document_text"]
            if non_doc:
                try:
                    ocr_map = scan_paths_ocr([bp[0] for bp in non_doc], n_procs=2, threads_per_proc=2, max_pixels=768)
                    for bp in non_doc:
                        raw = ocr_map.get(str(bp[0]), {})
                        has_txt, st = analyze_ocr_lines(raw.get("lines", []))
                        if has_txt:
                            bp[1] = "document_text"
                            bp[2] = 1.0
                            bp[4] = f" [OCR:{st['reason']}]"
                            ocr_overrides += 1
                except Exception as exc:
                    print(f"  [ocr-warn] {exc}")

        for p, label, conf, pr, ocr_tag in batch_preds:
            counts[label] += 1
            prob_str = " ".join(f"{c}={float(pr[i])*100:4.1f}%" for i, c in enumerate(classes))
            print(f"  [{label:13s}] ({conf*100:5.1f}%) | {prob_str}{ocr_tag} | {p.name}")

            if args.sort_into:
                dest_dir = Path(args.sort_into).expanduser() / label
                dest_file = dest_dir / p.name
                if not args.dry_run:
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    if args.move:
                        shutil.move(str(p), str(dest_file))
                    else:
                        shutil.copy2(str(p), str(dest_file))

    elapsed = time.perf_counter() - t_run
    print(
        f"\n[photo-clf] Classified {sum(counts.values())} photos in {elapsed:.2f}s "
        f"({elapsed/max(1, sum(counts.values()))*1e3:.1f} ms/photo) | Summary: {dict(counts)} "
        f"| ocr_doc_overrides={ocr_overrides}"
    )
    if args.sort_into:
        mode = "DRY-RUN" if args.dry_run else ("MOVED" if args.move else "COPIED")
        print(f"[photo-clf] {mode} into {args.sort_into}/{{{','.join(classes)}}}")


if __name__ == "__main__":
    main()

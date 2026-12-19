#!/usr/bin/env python3
"""
GUI-JEPA Distillation Dataset Viewer (`distill_data.pt`)
========================================================
Lightweight local web viewer to inspect the 1,680 training/validation images
and their 14x14 ViT-L/16 teacher latent norm heatmaps stored in `distill_data.pt`.

Usage:
    .venv/bin/python jepa/view_distill_dataset.py \
        --data jepa/checkpoints/student_20m/distill_data.pt \
        --port 8765
"""
from __future__ import annotations

import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GUI-JEPA Distillation Dataset Viewer</title>
<style>
  :root { --bg: #0f1115; --card: #181c23; --border: #2a303c; --text: #e6edf3; --muted: #8b949e; --accent: #58a6ff; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); }
  header { position: sticky; top: 0; z-index: 10; background: rgba(15,17,21,0.92); backdrop-filter: blur(8px);
           border-bottom: 1px solid var(--border); padding: 12px 20px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }
  h1 { margin: 0; font-size: 16px; font-weight: 600; }
  .stats { font-size: 13px; color: var(--muted); }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  button, select, input { background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 13px; }
  button { cursor: pointer; }
  button:hover:not(:disabled) { border-color: var(--accent); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.active { background: var(--accent); color: #0b0e14; border-color: var(--accent); font-weight: 600; }
  main { padding: 18px 20px 40px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(175px, 1fr)); gap: 12px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; cursor: pointer; transition: transform .1s, border-color .1s; }
  .card:hover { transform: translateY(-2px); border-color: var(--accent); }
  .card img { width: 100%; aspect-ratio: 1 / 1; object-fit: cover; display: block; background: #000; }
  .meta { padding: 6px 8px; font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; }
  .badge { font-size: 10px; padding: 1px 5px; border-radius: 4px; background: #233044; color: #79c0ff; }
  .badge.val { background: #3b2640; color: #e2a4ff; }
  .modal { position: fixed; inset: 0; background: rgba(0,0,0,0.78); display: none; align-items: center; justify-content: center; z-index: 50; padding: 20px; }
  .modal.open { display: flex; }
  .modal-box { background: var(--card); border: 1px solid var(--border); border-radius: 12px; max-width: 760px; width: 100%; padding: 18px; }
  .modal-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
  .modal-imgs { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .modal-imgs img { width: 100%; border-radius: 8px; border: 1px solid var(--border); image-rendering: auto; }
  .caption { font-size: 12px; color: var(--muted); margin-top: 6px; text-align: center; }
  .kv { margin-top: 12px; font-size: 12px; color: var(--muted); display: flex; gap: 16px; flex-wrap: wrap; }
</style>
</head>
<body>
<header>
  <div>
    <h1>GUI-JEPA Distillation Dataset Viewer</h1>
    <div class="stats" id="stats">Loading dataset metadata...</div>
  </div>
  <div class="controls">
    <button id="btn-all" class="active" onclick="setSplit('all')">All</button>
    <button id="btn-train" onclick="setSplit('train')">Train</button>
    <button id="btn-val" onclick="setSplit('val')">Val</button>
    <label style="font-size:12px;color:var(--muted);">Jump # <input id="jump" type="number" min="0" style="width:72px;" onchange="jumpTo()" /></label>
    <button id="prev" onclick="changePage(-1)">← Prev</button>
    <span id="page-info" style="font-size:13px;min-width:95px;text-align:center;">Page 1</span>
    <button id="next" onclick="changePage(1)">Next →</button>
  </div>
</header>
<main>
  <div class="grid" id="grid"></div>
</main>

<div class="modal" id="modal" onclick="if(event.target===this) closeModal()">
  <div class="modal-box">
    <div class="modal-head">
      <strong id="modal-title">Sample</strong>
      <button onclick="closeModal()">Close (Esc)</button>
    </div>
    <div class="modal-imgs">
      <div>
        <img id="modal-img" />
        <div class="caption">Input Screenshot (224×224)</div>
      </div>
      <div>
        <img id="modal-heat" />
        <div class="caption">ViT-L/16 Teacher 14×14 Latent Norm Heatmap</div>
      </div>
    </div>
    <div class="kv" id="modal-kv"></div>
  </div>
</div>

<script>
let meta = null;
let split = 'all';
let page = 0;
const pageSize = 60;

async function init() {
  const res = await fetch('/api/meta');
  meta = await res.json();
  document.getElementById('stats').textContent =
    `Total: ${meta.total} images (Train: ${meta.n_train}, Val: ${meta.n_val}) • Teacher latent: ${meta.latent_shape.join('×')} (${meta.latent_dtype}) • File: ${meta.file_mb} MB`;
  render();
}

function splitCount() {
  if (!meta) return 0;
  if (split === 'train') return meta.n_train;
  if (split === 'val') return meta.n_val;
  return meta.total;
}

function setSplit(s) {
  split = s;
  page = 0;
  for (const k of ['all', 'train', 'val']) {
    document.getElementById('btn-' + k).classList.toggle('active', k === s);
  }
  render();
}

function changePage(delta) {
  const maxPage = Math.max(0, Math.ceil(splitCount() / pageSize) - 1);
  page = Math.max(0, Math.min(maxPage, page + delta));
  render();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function jumpTo() {
  const idx = parseInt(document.getElementById('jump').value, 10);
  if (isNaN(idx) || idx < 0 || idx >= splitCount()) return;
  page = Math.floor(idx / pageSize);
  render();
}

function render() {
  const total = splitCount();
  const maxPage = Math.max(0, Math.ceil(total / pageSize) - 1);
  const start = page * pageSize;
  const end = Math.min(total, start + pageSize);
  document.getElementById('page-info').textContent = `Page ${page + 1} / ${maxPage + 1} (${start}–${Math.max(start, end - 1)})`;
  document.getElementById('prev').disabled = page === 0;
  document.getElementById('next').disabled = page >= maxPage;

  const grid = document.getElementById('grid');
  grid.innerHTML = '';
  for (let i = start; i < end; i++) {
    let realSplit = split;
    let realIdx = i;
    if (split === 'all') {
      if (i < meta.n_train) { realSplit = 'train'; realIdx = i; }
      else { realSplit = 'val'; realIdx = i - meta.n_train; }
    }
    const card = document.createElement('div');
    card.className = 'card';
    card.onclick = () => openModal(realSplit, realIdx, i);
    card.innerHTML = `
      <img loading="lazy" src="/img/${realSplit}/${realIdx}.jpg" />
      <div class="meta">
        <span>#${i}</span>
        <span class="badge ${realSplit === 'val' ? 'val' : ''}">${realSplit} [${realIdx}]</span>
      </div>`;
    grid.appendChild(card);
  }
}

async function openModal(s, idx, globalIdx) {
  document.getElementById('modal-title').textContent = `Sample #${globalIdx} (${s}[${idx}])`;
  document.getElementById('modal-img').src = `/img/${s}/${idx}.jpg`;
  document.getElementById('modal-heat').src = `/heat/${s}/${idx}.png`;
  document.getElementById('modal-kv').textContent = 'Loading latent stats...';
  document.getElementById('modal').classList.add('open');
  const st = await (await fetch(`/api/sample?split=${s}&idx=${idx}`)).json();
  document.getElementById('modal-kv').innerHTML =
    `<span><b>Latent mean:</b> ${st.mean}</span>` +
    `<span><b>Latent std:</b> ${st.std}</span>` +
    `<span><b>Patch norm min/max:</b> ${st.norm_min} / ${st.norm_max}</span>`;
}

function closeModal() { document.getElementById('modal').classList.remove('open'); }
window.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeModal(); });
init();
</script>
</body>
</html>
"""


def make_heatmap_png(img_u8: np.ndarray, latent: torch.Tensor) -> bytes:
    """Blend a 14x14 teacher patch-token L2 norm heatmap onto the 224x224 screenshot."""
    # latent: (196, 1024)
    norms = latent.float().norm(dim=-1).numpy().reshape(14, 14)
    nmin, nmax = float(norms.min()), float(norms.max())
    norm01 = (norms - nmin) / max(nmax - nmin, 1e-6)

    # Simple inferno-like RGB ramp (dark blue -> magenta -> yellow)
    r = np.clip(norm01 * 2.0, 0.0, 1.0)
    g = np.clip((norm01 - 0.35) * 1.6, 0.0, 1.0)
    b = np.clip(1.0 - np.abs(norm01 - 0.35) * 2.2, 0.0, 1.0)
    heat = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
    heat_img = Image.fromarray(heat).resize((224, 224), Image.BICUBIC)
    base_img = Image.fromarray(img_u8)
    blended = Image.blend(base_img, heat_img, alpha=0.5)
    buf = io.BytesIO()
    blended.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive web viewer for distill_data.pt")
    ap.add_argument(
        "--data",
        default=str(REPO_ROOT / "jepa" / "checkpoints" / "student_20m" / "distill_data.pt"),
        help="Path to distill_data.pt",
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    data_path = Path(args.data)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")

    print(f"[viewer] Loading {data_path} ...", flush=True)
    blob = torch.load(str(data_path), map_location="cpu")
    x_train = blob["x_train_u8"]  # (N, 3, 224, 224) uint8
    y_train = blob["y_train_fp16"]  # (N, 196, 1024) fp16
    x_val = blob["x_val_u8"]
    y_val = blob["y_val_fp16"]

    meta = {
        "n_train": int(x_train.size(0)),
        "n_val": int(x_val.size(0)),
        "total": int(x_train.size(0) + x_val.size(0)),
        "latent_shape": list(y_train.shape[1:]),
        "latent_dtype": str(y_train.dtype),
        "file_mb": round(data_path.stat().st_size / (1024 * 1024), 1),
    }

    def get_pair(split: str, idx: int):
        if split == "train":
            return x_train[idx], y_train[idx]
        return x_val[idx], y_val[idx]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send(self, code: int, ctype: str, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/" or path == "/index.html":
                self._send(200, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8"))
                return
            if path == "/api/meta":
                self._send(200, "application/json", json.dumps(meta).encode("utf-8"))
                return
            if path == "/api/sample":
                qs = parse_qs(parsed.query)
                s = qs.get("split", ["train"])[0]
                idx = int(qs.get("idx", ["0"])[0])
                _, lat = get_pair(s, idx)
                lf = lat.float()
                norms = lf.norm(dim=-1)
                info = {
                    "mean": round(float(lf.mean().item()), 4),
                    "std": round(float(lf.std().item()), 4),
                    "norm_min": round(float(norms.min().item()), 2),
                    "norm_max": round(float(norms.max().item()), 2),
                }
                self._send(200, "application/json", json.dumps(info).encode("utf-8"))
                return
            if path.startswith("/img/") and path.endswith(".jpg"):
                parts = path.split("/")
                s, idx = parts[2], int(parts[3][:-4])
                img_t, _ = get_pair(s, idx)
                arr = img_t.permute(1, 2, 0).numpy()
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, format="JPEG", quality=88)
                self._send(200, "image/jpeg", buf.getvalue())
                return
            if path.startswith("/heat/") and path.endswith(".png"):
                parts = path.split("/")
                s, idx = parts[2], int(parts[3][:-4])
                img_t, lat = get_pair(s, idx)
                arr = img_t.permute(1, 2, 0).numpy()
                self._send(200, "image/png", make_heatmap_png(arr, lat))
                return
            self._send(404, "text/plain", b"Not found")

    url = f"http://{args.host}:{args.port}"
    print(f"[viewer] Ready at {url} ({meta['total']} images: {meta['n_train']} train + {meta['n_val']} val)", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

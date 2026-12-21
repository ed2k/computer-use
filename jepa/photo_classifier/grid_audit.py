#!/usr/bin/env python3
"""
Full-Screen Tiled Photo Audit & Quick-Move Tool (Hover Left / Hover Right + Click)
==================================================================================
Audit thousands of already-classified photos in minutes!
Displays 20–48 photos at a time in an edge-to-edge full-screen grid for any folder
(`human/`, `document_text/`, `other/`).

Since there are only 3 classes, each tile is split into two hover zones:
  • Hover LEFT  half -> highlights the 1st alternative class  -> Click to move!
  • Hover RIGHT half -> highlights the 2nd alternative class  -> Click to move!
  • Don't click      -> photo stays in its current folder.

Mapping per active folder:
  Viewing `human/`         -> Left: `document_text` | Right: `other`
  Viewing `document_text/` -> Left: `human`         | Right: `other`
  Viewing `other/`         -> Left: `human`         | Right: `document_text`

Every moved photo is also zero-space hard-linked into
`~/Pictures/sorted/_verified_for_finetune/<new_class>/` so you can re-fine-tune
your 5.5M classifier on all fixes with one command!

Usage:
    .venv/bin/python jepa/photo_classifier/grid_audit.py
    .venv/bin/python jepa/photo_classifier/grid_audit.py --sorted-root ~/Pictures/sorted --port 8788
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import threading
import time
import urllib.parse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"}
CLASSES = ["human", "document_text", "other"]

OTHER_TWO = {
    "human": ("document_text", "other"),
    "document_text": ("human", "other"),
    "other": ("human", "document_text"),
}

CLASS_META = {
    "human": {"label": "Human", "short": "Human", "color": "#2563eb"},
    "document_text": {"label": "Document / Text", "short": "Doc", "color": "#059669"},
    "other": {"label": "Other", "short": "Other", "color": "#7c3aed"},
}
GRID_COLS = 12
GRID_ROWS = 9
GRID_SIZE = GRID_COLS * GRID_ROWS

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Photo Grid Audit — Hover Left/Right & Click to Move</title>
<style>
  * { box-sizing: border-box; user-select: none; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%;
    background: #0b0e14; color: #e8edf5;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif;
    overflow: hidden;
    display: flex; flex-direction: column;
  }
  .topbar {
    display: flex; align-items: center; gap: 8px;
    padding: 4px 10px; background: #141923; border-bottom: 1px solid #242c3d;
    flex-shrink: 0; flex-wrap: nowrap;
  }
  .tabs { display: flex; gap: 5px; }
  .tab {
    padding: 4px 10px; border-radius: 5px; border: 1px solid #2a3447;
    background: #1b2230; color: #b8c4d8; cursor: pointer; font-size: 12px; font-weight: 600;
  }
  .tab.active { color: #fff; border-color: transparent; }
  .tab.active[data-cls="human"] { background: #2563eb; }
  .tab.active[data-cls="document_text"] { background: #059669; }
  .tab.active[data-cls="other"] { background: #7c3aed; }

  .legend {
    display: flex; align-items: center; gap: 6px;
    font-size: 11px; padding: 3px 8px; border-radius: 5px; background: #1b2230;
    white-space: nowrap;
  }
  .pill {
    padding: 1px 6px; border-radius: 4px; color: #fff; font-weight: 700; font-size: 11px;
  }
  .spacer { flex: 1; }
  .controls { display: flex; align-items: center; gap: 5px; font-size: 12px; }
  button.ctrl {
    background: #232c3d; color: #e8edf5; border: 1px solid #334058;
    border-radius: 5px; padding: 4px 9px; font-size: 12px; font-weight: 600; cursor: pointer;
    white-space: nowrap;
  }
  button.ctrl:hover { background: #313e56; }
  button.ctrl.undo { background: #92400e; border-color: #b45309; }
  button.ctrl.undo:hover { background: #b45309; }
  .page-info { font-variant-numeric: tabular-nums; font-size: 12px; font-weight: 600; min-width: 96px; text-align: center; }

  .grid-wrap {
    flex: 1; min-height: 0; padding: 3px; overflow: hidden;
    display: grid; gap: 3px;
    grid-template-columns: repeat(12, minmax(0, 1fr));
    grid-template-rows: repeat(9, minmax(0, 1fr));
  }
  .tile {
    position: relative; min-width: 0; min-height: 0;
    background: #141923; border-radius: 3px; overflow: hidden;
    border: 1px solid transparent; cursor: pointer;
    display: flex; align-items: center; justify-content: center;
    transition: border-color 0.1s, opacity 0.15s;
  }
  .tile img {
    width: 100%; height: 100%; object-fit: contain; pointer-events: none; display: block;
  }

  /* Split left / right hover zones */
  .zone {
    position: absolute; top: 0; bottom: 0; width: 50%;
    display: flex; align-items: center; justify-content: center;
    opacity: 0; transition: opacity 0.08s ease;
    pointer-events: auto;
  }
  .zone.left { left: 0; border-right: 1px dashed rgba(255,255,255,0.4); }
  .zone.right { right: 0; }
  .zone:hover { opacity: 1; }
  .zone .badge {
    padding: 3px 5px; border-radius: 4px; color: #fff; font-weight: 800;
    font-size: 10px; text-align: center; box-shadow: 0 2px 8px rgba(0,0,0,0.6);
    line-height: 1.1; max-width: 96%; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }

  /* Visual state right after moving */
  .tile.moved { opacity: 0.22; border-color: #fbbf24; }
  .tile.moved .zone { display: none; }
  .tile .moved-stamp {
    display: none; position: absolute; inset: 0;
    align-items: center; justify-content: center;
    background: rgba(11,14,20,0.7); color: #fde68a;
    font-weight: 800; font-size: 10px; text-align: center; padding: 3px;
  }
  .tile.moved .moved-stamp { display: flex; }

  .toast {
    position: fixed; left: 50%; bottom: 16px; transform: translateX(-50%);
    background: rgba(17, 24, 39, 0.94); color: #7cffb2;
    border: 1px solid rgba(124, 255, 178, 0.35);
    padding: 7px 16px; border-radius: 8px; font-size: 13px; font-weight: 600;
    opacity: 0; pointer-events: none; transition: opacity 0.2s; z-index: 999;
  }
  .toast.show { opacity: 1; }
</style>
</head>
<body>
  <div class="topbar">
    <div class="tabs" id="tabs"></div>
    <div class="legend" id="legend"></div>
    <div class="spacer"></div>
    <div class="controls">
      <button class="ctrl" id="prevBtn" title="Previous page (Left arrow)">◀ Prev</button>
      <span class="page-info" id="pageInfo">Page 1 / 1</span>
      <button class="ctrl" id="nextBtn" title="Next page (Right arrow / Space)">Next ▶</button>
      <button class="ctrl undo" id="undoBtn" title="Undo last move (Z)">↩ Undo (<span id="movedTotal">0</span>)</button>
      <button class="ctrl" id="fsBtn" title="Toggle Fullscreen (F)">⛶ Fullscreen</button>
    </div>
  </div>
  <div class="grid-wrap" id="grid"></div>
  <div class="toast" id="toast"></div>

<script>
const PAGE_SIZE = 108; // Hard-coded 12 x 9 grid in one screen
let currentFolder = "human";
let page = 0;
let totalPages = 1;
let totalMoved = 0;
let classMeta = {};
let otherTwo = {};

const tabsEl = document.getElementById("tabs");
const legendEl = document.getElementById("legend");
const gridEl = document.getElementById("grid");
const pageInfoEl = document.getElementById("pageInfo");
const movedTotalEl = document.getElementById("movedTotal");
const toastEl = document.getElementById("toast");

let toastTimer = null;
function showToast(msg) {
  toastEl.textContent = msg;
  toastEl.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.remove("show"), 1800);
}

async function loadPage() {
  const resp = await fetch(`/api/list?folder=${encodeURIComponent(currentFolder)}&page=${page}&size=${PAGE_SIZE}`);
  const data = await resp.json();
  classMeta = data.class_meta;
  otherTwo = data.other_two;
  totalMoved = data.moved_session;
  movedTotalEl.textContent = String(totalMoved);

  // Render folder tabs with live counts
  tabsEl.innerHTML = "";
  for (const cls of ["human", "document_text", "other"]) {
    const b = document.createElement("button");
    b.className = "tab" + (cls === currentFolder ? " active" : "");
    b.dataset.cls = cls;
    b.textContent = `${classMeta[cls].label} (${data.counts[cls] || 0})`;
    b.onclick = () => { currentFolder = cls; page = 0; loadPage(); };
    tabsEl.appendChild(b);
  }

  const [leftCls, rightCls] = otherTwo[currentFolder];
  legendEl.innerHTML =
    `Hover <b>LEFT</b>: <span class="pill" style="background:${classMeta[leftCls].color}">← ${classMeta[leftCls].label}</span>` +
    ` &nbsp;|&nbsp; Hover <b>RIGHT</b>: <span class="pill" style="background:${classMeta[rightCls].color}">${classMeta[rightCls].label} →</span>` +
    ` &nbsp;|&nbsp; <b>Click</b> to move`;

  totalPages = Math.max(1, data.total_pages);
  if (page >= totalPages) page = totalPages - 1;
  pageInfoEl.textContent = `Page ${page + 1} / ${totalPages}`;

  // Render tiles
  gridEl.innerHTML = "";
  const leftMeta = classMeta[leftCls];
  const rightMeta = classMeta[rightCls];

  for (const fname of data.files) {
    const tile = document.createElement("div");
    tile.className = "tile";
    tile.title = fname;

    const img = document.createElement("img");
    img.loading = "lazy";
    img.src = `/api/thumb?folder=${encodeURIComponent(currentFolder)}&file=${encodeURIComponent(fname)}`;
    tile.appendChild(img);

    const zL = document.createElement("div");
    zL.className = "zone left";
    zL.style.background = hexToRgba(leftMeta.color, 0.45);
    zL.innerHTML = `<div class="badge" style="background:${leftMeta.color}">← ${leftMeta.short}</div>`;
    zL.onclick = (e) => { e.stopPropagation(); movePhoto(tile, fname, leftCls); };
    tile.appendChild(zL);

    const zR = document.createElement("div");
    zR.className = "zone right";
    zR.style.background = hexToRgba(rightMeta.color, 0.45);
    zR.innerHTML = `<div class="badge" style="background:${rightMeta.color}">${rightMeta.short} →</div>`;
    zR.onclick = (e) => { e.stopPropagation(); movePhoto(tile, fname, rightCls); };
    tile.appendChild(zR);

    const stamp = document.createElement("div");
    stamp.className = "moved-stamp";
    tile.appendChild(stamp);

    gridEl.appendChild(tile);
  }
}

function hexToRgba(hex, alpha) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
}

async function movePhoto(tile, fname, targetCls) {
  if (tile.classList.contains("moved")) return;
  const resp = await fetch("/api/move", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ src_folder: currentFolder, file: fname, dst_folder: targetCls }),
  });
  const res = await resp.json();
  if (res.ok) {
    tile.classList.add("moved");
    tile.querySelector(".moved-stamp").textContent = `MOVED → ${classMeta[targetCls].label}`;
    totalMoved = res.moved_session;
    movedTotalEl.textContent = String(totalMoved);
    // Update tab counts live
    for (const btn of tabsEl.querySelectorAll(".tab")) {
      const c = btn.dataset.cls;
      if (res.counts && c in res.counts) btn.textContent = `${classMeta[c].label} (${res.counts[c]})`;
    }
    showToast(`Moved ${fname} → ${classMeta[targetCls].label}`);
  } else {
    showToast(`Error: ${res.error || "failed"}`);
  }
}

async function undoLast() {
  const resp = await fetch("/api/undo", { method: "POST" });
  const res = await resp.json();
  if (res.ok) {
    showToast(`Undid move: restored ${res.file} → ${res.restored_folder}`);
    loadPage();
  } else {
    showToast("Nothing to undo");
  }
}

document.getElementById("prevBtn").onclick = () => { if (page > 0) { page--; loadPage(); } };
document.getElementById("nextBtn").onclick = () => { if (page + 1 < totalPages) { page++; loadPage(); } };
document.getElementById("undoBtn").onclick = undoLast;
document.getElementById("fsBtn").onclick = () => {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen().catch(() => {});
  else document.exitFullscreen().catch(() => {});
};

document.addEventListener("keydown", (e) => {
  if (e.key === "ArrowRight" || e.key === " ") {
    e.preventDefault();
    if (page + 1 < totalPages) { page++; loadPage(); }
  } else if (e.key === "ArrowLeft") {
    e.preventDefault();
    if (page > 0) { page--; loadPage(); }
  } else if (e.key === "z" || e.key === "Z") {
    undoLast();
  } else if (e.key === "f" || e.key === "F") {
    document.getElementById("fsBtn").click();
  }
});

loadPage();
</script>
</body>
</html>
"""


class AuditState:
    def __init__(self, sorted_root: Path):
        self.sorted_root = sorted_root
        self.verified_dir = sorted_root / "_verified_for_finetune"
        for c in CLASSES:
            (self.sorted_root / c).mkdir(parents=True, exist_ok=True)
            (self.verified_dir / c).mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.history: List[Tuple[Path, Path, Optional[Path]]] = []
        self.thumb_cache: OrderedDict[Tuple[str, str], bytes] = OrderedDict()
        self.max_cache = 1200

    def list_folder(self, cls_name: str) -> List[str]:
        d = self.sorted_root / cls_name
        if not d.is_dir():
            return []
        return sorted(
            [p.name for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        )

    def counts(self) -> Dict[str, int]:
        return {c: len(self.list_folder(c)) for c in CLASSES}

    def get_thumb(self, cls_name: str, fname: str, max_px: int = 240) -> Optional[bytes]:
        key = (cls_name, fname)
        with self.lock:
            if key in self.thumb_cache:
                self.thumb_cache.move_to_end(key)
                return self.thumb_cache[key]
        p = self.sorted_root / cls_name / fname
        if not p.is_file():
            return None
        try:
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            im.thumbnail((max_px, max_px), Image.BILINEAR)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=80)
            data = buf.getvalue()
        except Exception:
            return None
        with self.lock:
            self.thumb_cache[key] = data
            while len(self.thumb_cache) > self.max_cache:
                self.thumb_cache.popitem(last=False)
        return data

    def move_file(self, src_cls: str, fname: str, dst_cls: str) -> Dict:
        if src_cls not in CLASSES or dst_cls not in CLASSES or src_cls == dst_cls:
            return {"ok": False, "error": "invalid folders"}
        with self.lock:
            src = self.sorted_root / src_cls / fname
            if not src.is_file():
                return {"ok": False, "error": "file not found"}
            dst = self.sorted_root / dst_cls / fname
            if dst.exists():
                dst = self.sorted_root / dst_cls / f"aud_{int(time.time())}_{fname}"
            shutil.move(str(src), str(dst))
            hl = self.verified_dir / dst_cls / dst.name
            try:
                if not hl.exists():
                    os.link(str(dst), str(hl))
            except Exception:
                hl = None
            self.history.append((src, dst, hl))
            self.thumb_cache.pop((src_cls, fname), None)
            moved_n = len(self.history)
        return {"ok": True, "moved_session": moved_n, "counts": self.counts()}

    def undo(self) -> Dict:
        with self.lock:
            if not self.history:
                return {"ok": False}
            src, dst, hl = self.history.pop()
            if dst.exists():
                shutil.move(str(dst), str(src))
            if hl and hl.exists():
                try:
                    hl.unlink()
                except Exception:
                    pass
            return {"ok": True, "file": src.name, "restored_folder": src.parent.name}


def make_handler(state: AuditState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # keep terminal clean

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(u.query)
            if u.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif u.path == "/api/list":
                folder = qs.get("folder", ["human"])[0]
                if folder not in CLASSES:
                    folder = "human"
                page = max(0, int(qs.get("page", ["0"])[0]))
                size = GRID_SIZE  # Hard-coded 12 x 9 = 108 images per screen
                files = state.list_folder(folder)
                total_pages = max(1, (len(files) + size - 1) // size)
                page = min(page, total_pages - 1)
                slice_files = files[page * size : (page + 1) * size]
                self._json({
                    "folder": folder,
                    "page": page,
                    "total_pages": total_pages,
                    "files": slice_files,
                    "counts": state.counts(),
                    "moved_session": len(state.history),
                    "class_meta": CLASS_META,
                    "other_two": OTHER_TWO,
                })
            elif u.path == "/api/thumb":
                folder = qs.get("folder", ["human"])[0]
                fname = qs.get("file", [""])[0]
                data = state.get_thumb(folder, fname)
                if data is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "max-age=300")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            if self.path == "/api/move":
                req = json.loads(raw.decode("utf-8"))
                self._json(state.move_file(req.get("src_folder", ""), req.get("file", ""), req.get("dst_folder", "")))
            elif self.path == "/api/undo":
                self._json(state.undo())
            else:
                self.send_error(404)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Full-screen tiled photo audit tool (hover left/right & click to move)")
    ap.add_argument("--sorted-root", default="~/Pictures/sorted")
    ap.add_argument("--port", type=int, default=8788)
    args = ap.parse_args()

    state = AuditState(Path(args.sorted_root).expanduser())
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    print(f"[grid-audit] Serving {state.sorted_root} at http://127.0.0.1:{args.port} (Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print(f"\n[grid-audit] Stopped. Moved {len(state.history)} photos this session.")


if __name__ == "__main__":
    main()

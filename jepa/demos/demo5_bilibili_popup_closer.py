#!/usr/bin/env python3
"""
Demo 5: Watch Chrome Bilibili Tab & Auto-Close Login Popup with v4b YOLO-JEPA
=============================================================================
End-to-end real-world showcase of our single 22.41 MB offline v4b YOLO-JEPA
(`gui-jepa-yolo-19m-macos-v4b-q8_0.gguf`, 18.65M params):

  1. WATCH (Semantic Drift, ~35 ms/frame):
     Continuously encodes the Chrome Bilibili window with v4b's 5.52M ViT-Tiny
     backbone. Ignores idle frames; triggers when a modal/popup appears (or on
     periodic check).
  2. DETECT (Login Modal Confirmation):
     Checks Chrome accessibility tree (or Apple Vision OCR fallback) for Bilibili
     login popup cues ("登录", "密码登录", "短信登录", "扫描二维码", "立即登录",
     "login", "bili-mini-close-icon").
  3. GROUND CLOSE BUTTON (v4b YOLO-JEPA):
     Collects candidate UI boxes from Chrome Accessibility + v4b's built-in
     12 ms pure-pixel `TinyYoloBoxHead` (for unlabeled SVG `×` close icons!),
     and scores them with v4b's 8-action macOS policy for "Click close button".
  4. CLOSE + VERIFY (JEPA World-Model Auto-Retry):
     Clicks the predicted `×` button (headed mouse-click), re-encodes in ~35 ms
     to verify the popup actually vanished; if unchanged, auto-retries with
     `Escape` (`hotkey`)!

Usage:
    # Continuous live watcher on Google Chrome Bilibili tab (Ctrl-C to stop)
    .venv/bin/python jepa/demos/demo5_bilibili_popup_closer.py

    # Dry-run once (detects & logs target without clicking)
    .venv/bin/python jepa/demos/demo5_bilibili_popup_closer.py --once --dry-run

    # Watch Brave Browser instead of Google Chrome
    .venv/bin/python jepa/demos/demo5_bilibili_popup_closer.py --app "Brave Browser"
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wintypes
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

IS_WIN = sys.platform == "win32"

if IS_WIN:
    try:
        # Per-Monitor V2 DPI awareness so GetWindowRect / mss / SetCursorPos share physical pixels
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.desktop_adapter import snapshot_to_jepa_step
from jepa.gui_jepa.actions import build_macos_candidate_actions
from jepa.tiny_jepa_20m import encode_tiled_2x2_192, load_tiny_20m_from_gguf

LOGIN_POPUP_CUES = (
    # Chinese Bilibili login modal cues
    "密码登录",
    "短信登录",
    "扫描二维码",
    "扫码登录",
    "立即登录",
    "登录即可",
    "登录后",
    "请先登录",
    "账号登录",
    # English / Chrome-translated Bilibili login modal cues
    "scan qr code to login",
    "password login",
    "sms login",
    "after logging in",
    "qr code has expired",
    "login with qr",
    # DOM / accessibility identifiers
    "bili-mini-login",
    "bili-mini-close",
    "login-scan",
)

CLOSE_LABEL_CUES = (
    "close",
    "关闭",
    "bili-mini-close",
    "dismiss",
    "取消",
    "×",
    "✕",
)


WIN_APP_EXE_MAP = {
    "google chrome": ("chrome.exe",),
    "chrome": ("chrome.exe",),
    "microsoft edge": ("msedge.exe",),
    "edge": ("msedge.exe",),
    "brave browser": ("brave.exe",),
    "brave": ("brave.exe",),
    "firefox": ("firefox.exe",),
}

WIN_UIA_ROLE_MAP = {
    "ButtonControl": "button",
    "HyperlinkControl": "link",
    "TextControl": "statictext",
    "EditControl": "textfield",
    "GroupControl": "group",
    "DocumentControl": "webarea",
    "ImageControl": "image",
    "TabItemControl": "tab",
    "MenuItemControl": "menuitem",
    "CheckBoxControl": "checkbox",
    "RadioButtonControl": "radio",
    "ListControl": "list",
    "ListItemControl": "listitem",
    "PaneControl": "group",
    "CustomControl": "group",
}


def _win_get_process_exe(hwnd: int) -> str:
    pid = wintypes.DWORD()
    ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return ""
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    hproc = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not hproc:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(512)
        size = wintypes.DWORD(len(buf))
        if ctypes.windll.kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value).lower()
        return ""
    finally:
        ctypes.windll.kernel32.CloseHandle(hproc)


def _win_get_window_bounds(hwnd: int) -> Dict[str, float]:
    rect = wintypes.RECT()
    # Prefer DWMWA_EXTENDED_FRAME_BOUNDS (9) to exclude invisible Windows drop shadows
    DWMWA_EXTENDED_FRAME_BOUNDS = 9
    res = ctypes.windll.dwmapi.DwmGetWindowAttribute(
        hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect), ctypes.sizeof(rect)
    )
    if res != 0:
        ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return {
        "x": float(rect.left),
        "y": float(rect.top),
        "width": float(max(0, rect.right - rect.left)),
        "height": float(max(0, rect.bottom - rect.top)),
    }


def _win_focus_window(wid: str) -> None:
    hwnd = int(wid)
    user32 = ctypes.windll.user32
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    user32.SetForegroundWindow(hwnd)


def _win_click(cx: int, cy: int) -> None:
    user32 = ctypes.windll.user32
    user32.SetCursorPos(int(cx), int(cy))
    time.sleep(0.03)
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    time.sleep(0.03)
    user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)


def _win_press_key(key_name: str, wid: Optional[str] = None) -> None:
    if wid:
        _win_focus_window(wid)
        time.sleep(0.05)
    vk_map = {"escape": 0x1B, "space": 0x20, "return": 0x0D, "enter": 0x0D}
    vk = vk_map.get(key_name.lower())
    if vk is None:
        return
    user32 = ctypes.windll.user32
    KEYEVENTF_KEYUP = 0x0002
    user32.keybd_event(vk, 0, 0, 0)
    time.sleep(0.03)
    user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)


def _focus_app(app_name: str, wid: str) -> None:
    if IS_WIN:
        _win_focus_window(wid)
    else:
        subprocess.run(["open", "-a", app_name], check=False)


def _click_xy(cx: int, cy: int) -> None:
    if IS_WIN:
        _win_click(cx, cy)
    else:
        subprocess.run(["agent-desktop", "mouse-click", "--headed", f"--xy={cx},{cy}"], capture_output=True)


def _press_key(key_name: str, wid: str) -> None:
    if IS_WIN:
        _win_press_key(key_name, wid)
    else:
        subprocess.run(["agent-desktop", "press", "--headed", "--window-id", wid, key_name], capture_output=True)


def find_browser_bilibili_window(app_name: str = "Google Chrome") -> Optional[Dict[str, Any]]:
    """Find a visible browser window, preferring one whose title mentions Bilibili / 哔哩哔哩."""
    if IS_WIN:
        user32 = ctypes.windll.user32
        wanted_exes = WIN_APP_EXE_MAP.get(app_name.lower(), (app_name.lower(),))
        all_browser_exes = {"chrome.exe", "msedge.exe", "brave.exe", "firefox.exe"}
        matched_wins: List[Dict[str, Any]] = []
        any_bili_wins: List[Dict[str, Any]] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def enum_cb(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title:
                return True
            bounds = _win_get_window_bounds(hwnd)
            if bounds["width"] <= 300 or bounds["height"] <= 250:
                return True
            exe = _win_get_process_exe(hwnd)
            entry = {
                "id": str(hwnd),
                "app_name": exe or app_name,
                "title": title,
                "visible": True,
                "accessible": True,
                "bounds": bounds,
            }
            low_title = title.lower()
            is_bili = ("bilibili" in low_title) or ("哔哩哔哩" in low_title) or ("b站" in low_title)
            if exe in wanted_exes or any(w in exe for w in wanted_exes):
                matched_wins.append(entry)
            elif is_bili and exe in all_browser_exes:
                any_bili_wins.append(entry)
            return True

        user32.EnumWindows(enum_cb, 0)
        for w in matched_wins:
            t = w["title"].lower()
            if "bilibili" in t or "哔哩哔哩" in t or "b站" in t:
                return w
        if any_bili_wins:
            return any_bili_wins[0]
        return matched_wins[0] if matched_wins else None

    out = json.loads(subprocess.check_output(["agent-desktop", "list-windows"], text=True))
    wins = [
        w for w in out.get("data", [])
        if w.get("app_name") == app_name
        and w.get("visible")
        and w.get("bounds", {}).get("width", 0) > 300
        and w.get("bounds", {}).get("height", 0) > 250
    ]
    if not wins:
        return None
    for w in wins:
        title = (w.get("title") or "").lower()
        if "bilibili" in title or "哔哩哔哩" in title or "b站" in title:
            return w
    # Fall back to focused accessible window of that browser
    acc = [w for w in wins if w.get("accessible")]
    return acc[0] if acc else wins[0]


def capture_window_png(wid: str, win_bounds: Optional[Dict[str, float]] = None) -> Image.Image:
    if IS_WIN:
        import mss

        wb = win_bounds or _win_get_window_bounds(int(wid))
        mon = {
            "left": int(round(wb["x"])),
            "top": int(round(wb["y"])),
            "width": max(1, int(round(wb["width"]))),
            "height": max(1, int(round(wb["height"]))),
        }
        with mss.MSS() as sct:
            raw = sct.grab(mon)
            return Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        p = tmp.name
    try:
        if win_bounds:
            # Exact window rect via screencapture -R has ZERO macOS drop-shadow padding -> pixel-exact coords!
            rx = int(round(win_bounds["x"]))
            ry = int(round(win_bounds["y"]))
            rw = int(round(win_bounds["width"]))
            rh = int(round(win_bounds["height"]))
            r = subprocess.run(["screencapture", "-x", "-R", f"{rx},{ry},{rw},{rh}", p], capture_output=True)
            if r.returncode == 0 and os.path.getsize(p) > 0:
                return Image.open(p).convert("RGB")
        subprocess.run(["agent-desktop", "screenshot", "--window-id", wid, p], check=True, capture_output=True)
        return Image.open(p).convert("RGB")
    finally:
        if os.path.exists(p):
            os.remove(p)


def get_a11y_snapshot(wid: str) -> Optional[Dict[str, Any]]:
    if IS_WIN:
        try:
            import uiautomation as auto

            root_ctrl = auto.ControlFromHandle(int(wid))
            if not root_ctrl:
                return None

            # Prefer the web DocumentControl inside Chrome/Edge for fast, focused traversal
            doc_ctrl = root_ctrl.DocumentControl(searchDepth=8)
            start_ctrl = doc_ctrl if doc_ctrl.Exists(0.15, 0.05) else root_ctrl

            deadline = time.perf_counter() + 1.5
            count = [0]
            max_nodes = 450

            def build_node(ctrl, depth: int) -> Optional[Dict[str, Any]]:
                if depth > 14 or count[0] >= max_nodes or time.perf_counter() > deadline:
                    return None
                count[0] += 1
                try:
                    rect = ctrl.BoundingRectangle
                    bw = max(0, rect.right - rect.left)
                    bh = max(0, rect.bottom - rect.top)
                    bounds = {"x": float(rect.left), "y": float(rect.top), "width": float(bw), "height": float(bh)}
                except Exception:
                    bounds = {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0}

                try:
                    ctype = ctrl.ControlTypeName or ""
                    name = (ctrl.Name or "").strip()
                    aid = (ctrl.AutomationId or "").strip()
                except Exception:
                    ctype, name, aid = "", "", ""

                role = WIN_UIA_ROLE_MAP.get(ctype, ctype.replace("Control", "").lower() or "group")
                children_out: List[Dict[str, Any]] = []
                try:
                    for ch in ctrl.GetChildren():
                        if count[0] >= max_nodes or time.perf_counter() > deadline:
                            break
                        cn = build_node(ch, depth + 1)
                        if cn is not None:
                            children_out.append(cn)
                except Exception:
                    pass

                return {
                    "name": name,
                    "value": "",
                    "role": role,
                    "native_id": {"value": aid},
                    "bounds": bounds,
                    "available_actions": ["Click"] if role in ("button", "link", "tab", "menuitem") else [],
                    "children": children_out,
                }

            tree = build_node(start_ctrl, 0)
            return {"data": {"tree": tree}} if tree else None
        except Exception:
            return None

    try:
        raw = subprocess.check_output(
            ["agent-desktop", "snapshot", "--window-id", wid, "--include-bounds"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return json.loads(raw)
    except Exception:
        return None


_WIN_OCR_ENGINE = None


def _run_win_ocr_quick(im: Image.Image) -> List[Dict[str, Any]]:
    """Native Windows 10/11 WinRT OCR fallback (`Windows.Media.Ocr.OcrEngine`)."""
    global _WIN_OCR_ENGINE
    try:
        import asyncio
        from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
        from winrt.windows.media.ocr import OcrEngine
        from winrt.windows.storage.streams import DataWriter

        if _WIN_OCR_ENGINE is None:
            _WIN_OCR_ENGINE = OcrEngine.try_create_from_user_profile_languages()
        if _WIN_OCR_ENGINE is None:
            return []

        rgba = im.convert("RGBA")
        w, h = rgba.size
        writer = DataWriter()
        writer.write_bytes(rgba.tobytes())
        sb = SoftwareBitmap.create_copy_from_buffer(
            writer.detach_buffer(), BitmapPixelFormat.RGBA8, w, h
        )

        async def _recognize():
            return await _WIN_OCR_ENGINE.recognize_async(sb)

        res = asyncio.run(_recognize())
        items: List[Dict[str, Any]] = []
        for line in res.lines:
            words = list(line.words)
            if not words:
                continue
            x0 = min(wd.bounding_rect.x for wd in words)
            y0 = min(wd.bounding_rect.y for wd in words)
            x1 = max(wd.bounding_rect.x + wd.bounding_rect.width for wd in words)
            y1 = max(wd.bounding_rect.y + wd.bounding_rect.height for wd in words)
            items.append({
                "text": line.text,
                "x": float(x0),
                "y": float(y0),
                "w": float(max(1.0, x1 - x0)),
                "h": float(max(1.0, y1 - y0)),
            })
        return items
    except Exception:
        return []


def run_vision_ocr_quick(im: Image.Image) -> List[Dict[str, Any]]:
    """Optional fallback: Windows WinRT OCR (on Windows) or Apple Vision OCR (on macOS)."""
    if IS_WIN:
        return _run_win_ocr_quick(im)
    ocr_bin = REPO_ROOT / "jepa" / "vision_ocr_bin"
    if not ocr_bin.is_file():
        return []
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        p = tmp.name
    try:
        im.save(p)
        raw = subprocess.check_output([str(ocr_bin), p], text=True, timeout=10, stderr=subprocess.DEVNULL)
        return json.loads(raw or "[]")
    except Exception:
        return []
    finally:
        if os.path.exists(p):
            os.remove(p)


def detect_login_popup(
    snap: Optional[Dict[str, Any]],
    im: Image.Image,
    use_ocr_fallback: bool = True,
) -> Tuple[bool, str, List[Dict[str, Any]]]:
    """Return (is_login_popup_present, matched_cue, ocr_items_in_window_norm)."""
    ocr_norm: List[Dict[str, Any]] = []
    # 1. Fast check in Chrome accessibility tree
    if snap:
        tree_str = json.dumps(snap.get("data", {}), ensure_ascii=False).lower()
        for cue in LOGIN_POPUP_CUES:
            if cue.lower() in tree_str:
                return True, f"a11y:{cue}", ocr_norm

    # 2. Fallback: Apple Vision OCR on center 70% crop (where Bilibili login modal appears)
    if use_ocr_fallback:
        w, h = im.size
        ox, oy = int(w * 0.15), int(h * 0.10)
        crop = im.crop((ox, oy, int(w * 0.85), int(h * 0.90)))
        ocr_items = run_vision_ocr_quick(crop)
        for it in ocr_items:
            x0 = max(0.0, min(1.0, (ox + float(it.get("x", 0))) / w))
            y0 = max(0.0, min(1.0, (oy + float(it.get("y", 0))) / h))
            x1 = max(0.0, min(1.0, (ox + float(it.get("x", 0)) + max(16.0, float(it.get("w", 24)))) / w))
            y1 = max(0.0, min(1.0, (oy + float(it.get("y", 0)) + max(16.0, float(it.get("h", 24)))) / h))
            ocr_norm.append({"text": str(it.get("text", "")), "box": [x0, y0, x1, y1]})
        joined = " ".join(it["text"] for it in ocr_norm).lower()
        for cue in LOGIN_POPUP_CUES:
            if cue.lower() in joined:
                return True, f"ocr:{cue}", ocr_norm

    return False, "", ocr_norm


def find_modal_close_candidates(
    snap: Optional[Dict[str, Any]],
    win_bounds: Dict[str, float],
) -> List[Tuple[List[float], str]]:
    """Find the unlabeled 32x32 top-right `×` close node inside Bilibili's login modal container.

    Bilibili renders its modal close icon as an unlabeled `role=group` (`32x32` px) directly inside
    the modal container (`~820x460`) that wraps 'Scan QR Code to Login' / 'Password login' / '密码登录'.
    """
    if not snap:
        return []
    tree = snap.get("data", {}).get("tree")
    if not isinstance(tree, dict):
        return []

    def find_chain(node, path):
        if not isinstance(node, dict):
            return None
        txt = f"{node.get('name') or ''} {node.get('value') or ''}".lower()
        if any(c in txt for c in LOGIN_POPUP_CUES):
            return path + [node]
        for ch in node.get("children") or []:
            r = find_chain(ch, path + [node])
            if r:
                return r
        return None

    chain = find_chain(tree, [])
    if not chain or len(chain) < 2:
        return []

    # Find the modal container ancestor (width 400..1100, height 250..700)
    modal = None
    for anc in reversed(chain[:-1]):
        b = anc.get("bounds") or {}
        w, h = float(b.get("width", 0)), float(b.get("height", 0))
        if 350 <= w <= 1100 and 220 <= h <= 750:
            modal = anc
            break
    if modal is None:
        modal = chain[-3] if len(chain) >= 3 else chain[-2]

    mb = modal.get("bounds") or {}
    mx0, my0 = float(mb.get("x", 0)), float(mb.get("y", 0))
    mw, mh = float(mb.get("width", 0)), float(mb.get("height", 0))
    mx1 = mx0 + mw
    wx, wy = float(win_bounds["x"]), float(win_bounds["y"])
    ww, wh = max(1.0, float(win_bounds["width"])), max(1.0, float(win_bounds["height"]))

    out: List[Tuple[List[float], str]] = []

    def walk_close(n):
        if not isinstance(n, dict):
            return
        b = n.get("bounds") or {}
        bw, bh = float(b.get("width", 0)), float(b.get("height", 0))
        bx, by = float(b.get("x", 0)), float(b.get("y", 0))
        # Top-right square icon inside modal (e.g. 32x32 at x=mx1-52, y=my0+20)
        if 14 <= bw <= 56 and 14 <= bh <= 56 and bx >= mx1 - 95 and by <= my0 + 95 and bx >= mx0 and by >= my0:
            box = [
                max(0.0, min(1.0, (bx - wx) / ww)),
                max(0.0, min(1.0, (by - wy) / wh)),
                max(0.0, min(1.0, (bx + bw - wx) / ww)),
                max(0.0, min(1.0, (by + bh - wy) / wh)),
            ]
            out.append((box, f"modal close button × | {n.get('role') or 'group'}"))
        for ch in n.get("children") or []:
            walk_close(ch)

    walk_close(modal)
    # Fallback: synthetic top-right corner of the exact modal box (mx1 - 36, my0 + 36)
    if not out and mw > 200 and mh > 150:
        cx_abs, cy_abs = mx1 - 36.0, my0 + 36.0
        box = [
            max(0.0, min(1.0, (cx_abs - 16 - wx) / ww)),
            max(0.0, min(1.0, (cy_abs - 16 - wy) / wh)),
            max(0.0, min(1.0, (cx_abs + 16 - wx) / ww)),
            max(0.0, min(1.0, (cy_abs + 16 - wy) / wh)),
        ]
        out.append((box, "modal close button × | top-right"))
    return out


@torch.no_grad()
def locate_close_button_with_yolo_jepa(
    model,
    tok,
    h14: torch.Tensor,
    h28: torch.Tensor,
    snap: Optional[Dict[str, Any]],
    win_bounds: Dict[str, float],
    dev: torch.device,
    ocr_norm: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Tuple[int, int, str, float]]:
    """Use v4b YOLO-JEPA (merging a11y + OCR `×` + 12ms pure-pixel YOLO boxes) to find the modal's `×` close button.

    Returns (screen_x, screen_y, source_label, score) or None.
    """
    cand_bounds_list: List[List[float]] = []
    cand_flags_list: List[List[float]] = []
    cand_texts_list: List[str] = []

    # 0a. Exact unlabeled top-right close icon inside Bilibili's login modal container
    for mbox, mlbl in find_modal_close_candidates(snap, win_bounds):
        cand_bounds_list.append(mbox)
        cand_flags_list.append([1.0, 0.0, 0.0, 0.0])
        cand_texts_list.append(mlbl)

    # 0b. Any explicit close-icon (`×` / `✕` / `close`) detected by OCR inside the modal area
    for it in (ocr_norm or []):
        t = it["text"].strip()
        if t in ("×", "✕", "✖", "X", "x") or any(c in t.lower() for c in ("close", "关闭")):
            cand_bounds_list.append(it["box"])
            cand_flags_list.append([1.0, 0.0, 0.0, 0.0])
            cand_texts_list.append(f"close button {t} | ocr")

    # 1. Collect compact button/icon boxes inside the central modal region (skip background nav links!)
    if snap:
        step = snapshot_to_jepa_step(snap, window_bounds=win_bounds, require_ref=False)
        for i in range(step["cand_bounds"].size(0)):
            x0, y0, x1, y1 = step["cand_bounds"][i].tolist()
            bw, bh = x1 - x0, y1 - y0
            cx_n, cy_n = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            txt = step["cand_texts"][i]
            low = txt.lower()
            is_close_lbl = any(c in low for c in CLOSE_LABEL_CUES)
            if is_close_lbl and y0 >= 0.10:
                cand_bounds_list.append([x0, y0, x1, y1])
                cand_flags_list.append(step["cand_flags"][i].tolist())
                cand_texts_list.append(txt)
            elif "| link" not in low and 0.20 <= cx_n <= 0.85 and 0.15 <= cy_n <= 0.60 and bw < 0.08 and bh < 0.08:
                cand_bounds_list.append([x0, y0, x1, y1])
                cand_flags_list.append(step["cand_flags"][i].tolist())
                cand_texts_list.append(txt)

    # 2. Add v4b's built-in pure-pixel YOLO UI boxes inside the upper modal region (catches unlabeled SVG `×` icons!)
    y_boxes, y_flags, y_scores = model.yolo_head.decode_boxes(h28, conf_thresh=0.22, iou_thresh=0.45, max_boxes=32)
    for i in range(y_boxes.size(0)):
        x0, y0, x1, y1 = y_boxes[i].tolist()
        bw, bh = x1 - x0, y1 - y0
        cx_n, cy_n = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        if 0.25 <= cx_n <= 0.85 and 0.15 <= cy_n <= 0.55 and bw < 0.10 and bh < 0.10:
            cand_bounds_list.append([x0, y0, x1, y1])
            cand_flags_list.append(y_flags[i].tolist())
            pos_hint = "close icon button" if (cx_n >= 0.55 and cy_n <= 0.42) else "ui icon"
            cand_texts_list.append(f"yolo {pos_hint}")

    if not cand_bounds_list:
        return None

    # If explicit close-icon candidates (`×`, `close`, `关闭`) exist, restrict scoring to them + top YOLO close icons
    close_first = [i for i, t in enumerate(cand_texts_list) if any(c in t.lower() for c in CLOSE_LABEL_CUES)]
    if close_first:
        keep = close_first[:16]
    else:
        keep = list(range(min(24, len(cand_texts_list))))

    cb = torch.tensor([cand_bounds_list[i] for i in keep], dtype=torch.float32)
    cf = torch.tensor([cand_flags_list[i] for i in keep], dtype=torch.float32)
    ctexts = [cand_texts_list[i] for i in keep]

    acts, metas = build_macos_candidate_actions({"cand_bounds": cb, "cand_flags": cf}, include_double_right=False)
    goal = "Click the close button to dismiss the login popup"
    embs = model.encode_texts(tok, [goal] + ctexts, dev)
    scores, _, _ = model.score_candidates(h14, h28, acts, metas, cb, cf, embs[0], embs[1:])

    # Restrict to click candidates for coordinate lookup
    click_js = [j for j, m in enumerate(metas) if m["kind"] == "click"]
    if not click_js:
        return None
    best_j = max(click_js, key=lambda j: float(scores[j].item()))
    ci = metas[best_j]["cand"]
    x0, y0, x1, y1 = cb[ci].tolist()
    cx = int(win_bounds["x"] + ((x0 + x1) / 2.0) * win_bounds["width"])
    cy = int(win_bounds["y"] + ((y0 + y1) / 2.0) * win_bounds["height"])
    return cx, cy, ctexts[ci].replace("\n", " ")[:50], float(scores[best_j].item())


PLAY_LABEL_CUES = (
    "play",
    "播放",
    "bpx-player-ctrl-play",
    "bpx-player-state-play",
    "resume",
)


@torch.no_grad()
def locate_play_target_with_yolo_jepa(
    model,
    tok,
    h14: torch.Tensor,
    h28: torch.Tensor,
    snap: Optional[Dict[str, Any]],
    win_bounds: Dict[str, float],
    dev: torch.device,
) -> Tuple[int, int, str, float]:
    """Locate Bilibili's Play button (or video player center) after closing the login popup."""
    cand_bounds_list: List[List[float]] = []
    cand_flags_list: List[List[float]] = []
    cand_texts_list: List[str] = []

    if snap:
        step = snapshot_to_jepa_step(snap, window_bounds=win_bounds, require_ref=False)
        for i in range(step["cand_bounds"].size(0)):
            x0, y0, x1, y1 = step["cand_bounds"][i].tolist()
            txt = step["cand_texts"][i]
            low = txt.lower()
            if any(c in low for c in PLAY_LABEL_CUES) and y0 >= 0.12:
                cand_bounds_list.append([x0, y0, x1, y1])
                cand_flags_list.append(step["cand_flags"][i].tolist())
                cand_texts_list.append(txt)

    # Also add v4b YOLO boxes inside the video player area (left-center of Bilibili watch page)
    y_boxes, y_flags, _ = model.yolo_head.decode_boxes(h28, conf_thresh=0.22, iou_thresh=0.45, max_boxes=24)
    for i in range(y_boxes.size(0)):
        x0, y0, x1, y1 = y_boxes[i].tolist()
        cx_n, cy_n = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        if 0.05 <= cx_n <= 0.72 and 0.18 <= cy_n <= 0.85 and (x1 - x0) < 0.15 and (y1 - y0) < 0.15:
            cand_bounds_list.append([x0, y0, x1, y1])
            cand_flags_list.append(y_flags[i].tolist())
            cand_texts_list.append("yolo play button")

    # Always include the standard Bilibili video player center as a safe fallback candidate
    cand_bounds_list.append([0.32, 0.40, 0.42, 0.52])
    cand_flags_list.append([1.0, 0.0, 0.0, 0.0])
    cand_texts_list.append("video player center play | fallback")

    cb = torch.tensor(cand_bounds_list[:24], dtype=torch.float32)
    cf = torch.tensor(cand_flags_list[:24], dtype=torch.float32)
    ctexts = cand_texts_list[:24]

    acts, metas = build_macos_candidate_actions({"cand_bounds": cb, "cand_flags": cf}, include_double_right=False)
    goal = "Click the play button to resume the video"
    embs = model.encode_texts(tok, [goal] + ctexts, dev)
    scores, _, _ = model.score_candidates(h14, h28, acts, metas, cb, cf, embs[0], embs[1:])
    click_js = [j for j, m in enumerate(metas) if m["kind"] == "click"]
    best_j = max(click_js, key=lambda j: float(scores[j].item()))
    ci = metas[best_j]["cand"]
    x0, y0, x1, y1 = cb[ci].tolist()
    cx = int(win_bounds["x"] + ((x0 + x1) / 2.0) * win_bounds["width"])
    cy = int(win_bounds["y"] + ((y0 + y1) / 2.0) * win_bounds["height"])
    return cx, cy, ctexts[ci].replace("\n", " ")[:50], float(scores[best_j].item())


def resume_bilibili_video(
    model,
    tok,
    wid: str,
    wb: Dict[str, float],
    dev: torch.device,
    dry_run: bool = False,
) -> torch.Tensor:
    """Click Play (or video center) to resume playback, then verify video motion via JEPA drift."""
    time.sleep(0.35)
    im_p = capture_window_png(wid, wb)
    snap_p = get_a11y_snapshot(wid)
    h14_p, h28_p = encode_tiled_2x2_192(model, im_p, dev)
    px, py, plbl, psc = locate_play_target_with_yolo_jepa(model, tok, h14_p, h28_p, snap_p, wb, dev)
    print(f"  [resume] Clicking play target: ({px},{py}) score={psc:+5.2f} | {plbl}", flush=True)
    if dry_run:
        return h14_p

    _click_xy(px, py)
    time.sleep(0.6)

    # Verify video is actually moving (compare two frames 0.5s apart via 5.5M ViT-Tiny)
    im_v1 = capture_window_png(wid, wb)
    h_v1, _ = encode_tiled_2x2_192(model, im_v1, dev)
    time.sleep(0.5)
    im_v2 = capture_window_png(wid, wb)
    h_v2, _ = encode_tiled_2x2_192(model, im_v2, dev)
    motion_drift = float((1.0 - F.cosine_similarity(h_v1, h_v2, dim=-1)).mean().item())
    if motion_drift >= 0.003:
        print(f"  [resume] VIDEO_PLAYING confirmed! (frame-to-frame motion drift={motion_drift:.4f})", flush=True)
        return h_v2
    else:
        print(f"  [resume] Video still looks paused (drift={motion_drift:.4f}) -> sending Space hotkey!", flush=True)
        _press_key("space", wid)
        time.sleep(0.4)
        im_v3 = capture_window_png(wid, wb)
        h_v3, _ = encode_tiled_2x2_192(model, im_v3, dev)
        return h_v3


def main() -> None:
    ap = argparse.ArgumentParser(description="Watch Chrome Bilibili tab & auto-close login popup with v4b YOLO-JEPA")
    ap.add_argument("--app", default="Google Chrome", help="Browser app name (default: 'Google Chrome')")
    ap.add_argument("--interval", type=float, default=1.0, help="Seconds between watcher frames")
    ap.add_argument("--drift-thresh", type=float, default=0.03, help="Semantic drift threshold to trigger popup check")
    ap.add_argument("--check-every", type=int, default=4, help="Also check for popup every N frames even if static")
    ap.add_argument("--once", action="store_true", help="Check once and exit")
    ap.add_argument("--dry-run", action="store_true", help="Log detections without clicking or pressing Escape")
    ap.add_argument("--no-ocr", action="store_true", help="Skip Apple Vision OCR fallback")
    ap.add_argument("--no-resume", action="store_true", help="Do not click Play after closing login popup")
    ap.add_argument(
        "--gguf",
        default=str(REPO_ROOT / "jepa" / "checkpoints" / "macos_v4_yolo" / "gui-jepa-yolo-19m-macos-v4b-q8_0.gguf"),
    )
    args = ap.parse_args()

    dev = torch.device("cpu")
    t0 = time.perf_counter()
    model, tok, meta = load_tiny_20m_from_gguf(args.gguf, device=dev)
    print(f"[bilibili-watcher] Loaded v4b YOLO-JEPA ({Path(args.gguf).name}) in {(time.perf_counter()-t0)*1e3:.0f} ms", flush=True)

    h_prev = None
    frame = 0
    try:
        while True:
            frame += 1
            win = find_browser_bilibili_window(args.app)
            if not win:
                print(f"[frame {frame:03d}] No visible '{args.app}' window found; waiting...", flush=True)
                if args.once:
                    break
                time.sleep(args.interval)
                continue

            wid, wb = win["id"], win["bounds"]
            title = (win.get("title") or "")[:45]
            im = capture_window_png(wid, wb)

            t_e = time.perf_counter()
            h14, h28 = encode_tiled_2x2_192(model, im, dev)
            enc_ms = (time.perf_counter() - t_e) * 1e3

            mean_drift = 0.0
            if h_prev is not None:
                mean_drift = float((1.0 - F.cosine_similarity(h14, h_prev, dim=-1)).mean().item())

            should_check = args.once or (h_prev is None) or (mean_drift >= args.drift_thresh) or (frame % args.check_every == 0)
            if should_check:
                snap = get_a11y_snapshot(wid)
                is_popup, cue, ocr_norm = detect_login_popup(snap, im, use_ocr_fallback=(not args.no_ocr))
                if is_popup:
                    print(f"\n[ALERT frame {frame:03d}] Bilibili login popup detected! (cue={cue}, drift={mean_drift:.4f}, win={title!r})", flush=True)
                    # Always grab OCR close-icon (`×`) candidates when popup is active (Bilibili hides `×` from Chrome a11y!)
                    if not ocr_norm and not args.no_ocr:
                        w_i, h_i = im.size
                        ox, oy = int(w_i * 0.15), int(h_i * 0.10)
                        for it in run_vision_ocr_quick(im.crop((ox, oy, int(w_i * 0.85), int(h_i * 0.90)))):
                            x0 = max(0.0, min(1.0, (ox + float(it.get("x", 0))) / w_i))
                            y0 = max(0.0, min(1.0, (oy + float(it.get("y", 0))) / h_i))
                            x1 = max(0.0, min(1.0, (ox + float(it.get("x", 0)) + max(16.0, float(it.get("w", 24)))) / w_i))
                            y1 = max(0.0, min(1.0, (oy + float(it.get("y", 0)) + max(16.0, float(it.get("h", 24)))) / h_i))
                            ocr_norm.append({"text": str(it.get("text", "")), "box": [x0, y0, x1, y1]})
                    hit = locate_close_button_with_yolo_jepa(model, tok, h14, h28, snap, wb, dev, ocr_norm=ocr_norm)
                    if hit:
                        cx, cy, lbl, sc = hit
                        print(f"  [yolo-jepa] Predicted close target: ({cx},{cy}) score={sc:+5.2f} | {lbl}", flush=True)
                        if not args.dry_run:
                            _focus_app(args.app, wid)
                            time.sleep(0.15)
                            _click_xy(cx, cy)
                            time.sleep(0.45)

                            # JEPA World-Model Verification (~35 ms): did the popup actually close?
                            im_after = capture_window_png(wid, wb)
                            h14_after, _ = encode_tiled_2x2_192(model, im_after, dev)
                            verify_drift = float((1.0 - F.cosine_similarity(h14_after, h14, dim=-1)).mean().item())
                            if verify_drift >= 0.02:
                                print(f"  [verify] POPUP_CLOSED confirmed! (post-click drift={verify_drift:.4f})", flush=True)
                                h14 = h14_after
                            else:
                                print(f"  [verify] Click had low drift ({verify_drift:.4f}) -> auto-retry with Escape hotkey!", flush=True)
                                _press_key("escape", wid)
                                time.sleep(0.35)
                                im_esc = capture_window_png(wid, wb)
                                h14, _ = encode_tiled_2x2_192(model, im_esc, dev)
                            if not args.no_resume:
                                h14 = resume_bilibili_video(model, tok, wid, wb, dev, dry_run=args.dry_run)
                        else:
                            print("  [dry-run] Skipping click.", flush=True)
                    else:
                        print("  [fallback] No close box found -> sending Escape hotkey", flush=True)
                        if not args.dry_run:
                            _press_key("escape", wid)
                else:
                    print(f"[frame {frame:03d}] OK (no login popup) | drift={mean_drift:.4f} | enc={enc_ms:.0f}ms | {title}", flush=True)
            else:
                print(f"[frame {frame:03d}] IDLE | drift={mean_drift:.4f} | enc={enc_ms:.0f}ms", flush=True)

            h_prev = h14
            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[bilibili-watcher] Stopped.")


if __name__ == "__main__":
    main()

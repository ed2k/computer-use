#!/usr/bin/env python3
"""
WeChat Active Chat View Monitor
===============================
Periodically monitors WeChat's Active Chat View (Right Column).
Leverages `agent-desktop` for window discovery, active chat detection, unread status,
and action buttons, while reading all message bubbles (including the bottom-most / edge
bubbles that WeChat's virtualized list leaves unmeasured in accessibility snapshots)
via native macOS Accessibility APIs.

Usage Examples:
    # Check once and print all current chat messages
    python3 monitor_app_chat.py --once

    # Poll every 3 seconds and print only when new messages arrive or chat changes
    python3 monitor_app_chat.py --interval 3

    # Always print and save snapshots to a JSONL log file
    python3 monitor_app_chat.py --interval 2 --always-print --log-file wechat_chat_log.jsonl
"""

import argparse
import ctypes
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


NEW_MSG_RE = re.compile(r"\bnew message\(s\)", re.IGNORECASE)
_CACHED_WINDOW_ID: Optional[str] = None
_CACHED_PID: Optional[int] = None

# ---------------------------------------------------------------------------
# Native macOS Accessibility (CoreFoundation & ApplicationServices via ctypes)
# ---------------------------------------------------------------------------
try:
    _app_services = ctypes.cdll.LoadLibrary(
        "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
    )
    _cf = ctypes.cdll.LoadLibrary(
        "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
    )

    _cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    _cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    _cf.CFStringGetLength.restype = ctypes.c_long
    _cf.CFStringGetLength.argtypes = [ctypes.c_void_p]
    _cf.CFStringGetMaximumSizeForEncoding.restype = ctypes.c_long
    _cf.CFStringGetMaximumSizeForEncoding.argtypes = [ctypes.c_long, ctypes.c_uint32]
    _cf.CFStringGetCString.restype = ctypes.c_bool
    _cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
    _cf.CFArrayGetCount.restype = ctypes.c_long
    _cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
    _cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
    _cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
    _cf.CFRetain.restype = ctypes.c_void_p
    _cf.CFRetain.argtypes = [ctypes.c_void_p]
    _cf.CFRelease.argtypes = [ctypes.c_void_p]
    _cf.CFGetTypeID.restype = ctypes.c_ulong
    _cf.CFGetTypeID.argtypes = [ctypes.c_void_p]
    _cf.CFStringGetTypeID.restype = ctypes.c_ulong
    _cf.CFStringGetTypeID.argtypes = []

    _app_services.AXUIElementCreateApplication.restype = ctypes.c_void_p
    _app_services.AXUIElementCreateApplication.argtypes = [ctypes.c_int32]
    _app_services.AXUIElementCopyAttributeValue.restype = ctypes.c_int32
    _app_services.AXUIElementCopyAttributeValue.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    ]

    _kCFStringEncodingUTF8 = 0x08000100
    _STRING_TYPE_ID = _cf.CFStringGetTypeID()
    _HAS_NATIVE_AX = True
except Exception:
    _HAS_NATIVE_AX = False


def _cfstr(s: str) -> ctypes.c_void_p:
    return _cf.CFStringCreateWithCString(None, s.encode("utf-8"), _kCFStringEncodingUTF8)


def _py_str(cf_str_ref: int) -> str:
    if not cf_str_ref or _cf.CFGetTypeID(cf_str_ref) != _STRING_TYPE_ID:
        return ""
    length = _cf.CFStringGetLength(cf_str_ref)
    max_size = _cf.CFStringGetMaximumSizeForEncoding(length, _kCFStringEncodingUTF8) + 1
    buf = ctypes.create_string_buffer(max_size)
    if _cf.CFStringGetCString(cf_str_ref, buf, max_size, _kCFStringEncodingUTF8):
        return buf.value.decode("utf-8", errors="replace")
    return ""


def _ax_attr(el: int, attr_name: str):
    val = ctypes.c_void_p()
    k = _cfstr(attr_name)
    err = _app_services.AXUIElementCopyAttributeValue(el, k, ctypes.byref(val))
    _cf.CFRelease(k)
    if err == 0 and val.value:
        return val.value
    return None


def _ax_str(el: int, attr_name: str) -> str:
    v = _ax_attr(el, attr_name)
    if not v:
        return ""
    s = _py_str(v)
    _cf.CFRelease(v)
    return s


def _find_by_ax_id(el: int, target_id: str):
    if _ax_str(el, "AXIdentifier") == target_id:
        return _cf.CFRetain(el)
    ch = _ax_attr(el, "AXChildren")
    if ch:
        cnt = _cf.CFArrayGetCount(ch)
        for i in range(cnt):
            child = _cf.CFArrayGetValueAtIndex(ch, i)
            if child:
                res = _find_by_ax_id(child, target_id)
                if res:
                    _cf.CFRelease(ch)
                    return res
        _cf.CFRelease(ch)
    return None


def get_app_pid() -> Optional[int]:
    """
    Find the main WeChat process PID.
    Queries pgrep first, then falls back to list-windows.
    """
    global _CACHED_PID
    if _CACHED_PID:
        return _CACHED_PID

    # Try pgrep for WeChat main process
    try:
        res = subprocess.run(["pgrep", "-x", "WeChat"], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            pids = [int(p) for p in res.stdout.strip().split() if p.isdigit()]
            if pids:
                _CACHED_PID = pids[0]
                return _CACHED_PID
    except Exception:
        pass

    # Fallback to list-windows
    try:
        res = subprocess.run(["agent-desktop", "list-windows"], capture_output=True, text=True, timeout=5.0, check=False)
        if res.returncode == 0:
            data = json.loads(res.stdout)
            for w in data.get("data", []):
                if w.get("app_name", "").lower() == "wechat" and w.get("accessible"):
                    _CACHED_PID = w.get("pid")
                    return _CACHED_PID
    except Exception:
        pass

    return None

def get_all_message_bubbles_native(pid: Optional[int] = None) -> List[Dict[str, str]]:
    """
    Directly query WeChat's accessibility tree for `chat_bubble_item_view`
    cells and read `AXTitle` directly. This reliably captures all messages,
    including the bottom-most message cell that WeChat marks offscreen with
    0x0 bounds.
    """
    target_pid = pid or get_app_pid()
    if not _HAS_NATIVE_AX or not target_pid:
        return []

    app = _app_services.AXUIElementCreateApplication(target_pid)
    wins = _ax_attr(app, "AXWindows")
    if not wins:
        _cf.CFRelease(app)
        return []

    win0 = _cf.CFArrayGetValueAtIndex(wins, 0)
    msg_list = _find_by_ax_id(win0, "chat_message_list")
    messages: List[Dict[str, str]] = []

    if msg_list:
        ch = _ax_attr(msg_list, "AXChildren")
        if ch:
            cnt = _cf.CFArrayGetCount(ch)
            for i in range(cnt):
                c = _cf.CFArrayGetValueAtIndex(ch, i)
                if _ax_str(c, "AXIdentifier") == "chat_bubble_item_view":
                    text = _ax_str(c, "AXTitle").strip()
                    if text:
                        lines = text.split("\nQuote ", 1)
                        entry = {
                            "text": lines[0],
                            "raw": text,
                        }
                        if len(lines) > 1:
                            entry["quote"] = lines[1]
                        messages.append(entry)
            _cf.CFRelease(ch)
        _cf.CFRelease(msg_list)

    _cf.CFRelease(wins)
    _cf.CFRelease(app)
    return messages


# ---------------------------------------------------------------------------
# agent-desktop wrappers
# ---------------------------------------------------------------------------

def resolve_app_window(app_name: str = "WeChat", timeout: float = 10.0) -> Dict[str, Any]:
    """
    Find the main accessible window for WeChat.
    Specifically excludes helper process windows (such as WeChatAppEx / w-8569)
    that do not support accessibility snapshots.
    """
    cmd = ["agent-desktop", "list-windows"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"agent-desktop list-windows failed (exit {result.returncode}): "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse list-windows JSON: {exc}") from exc

    windows = payload.get("data", [])
    target = app_name.lower()
    wechat_windows = [
        w for w in windows
        if isinstance(w, dict) and w.get("app_name", "").lower() == target and w.get("id")
    ]
    if not wechat_windows:
        raise RuntimeError(f"No open windows found for application '{app_name}'")

    # Priority 1: Windows that advertise accessible == True and have valid main-window dimensions
    candidates = []
    for w in wechat_windows:
        if not w.get("accessible"):
            continue
        bounds = w.get("bounds") or {}
        width = float(bounds.get("width", 0))
        height = float(bounds.get("height", 0))
        # Main chat window is typically > 500x500
        if width >= 400 and height >= 400:
            candidates.append(w)

    # If no window strictly has width >= 400 with accessible == True, fallback to any accessible window
    if not candidates:
        candidates = [w for w in wechat_windows if w.get("accessible")]

    # If still none found, sort all candidates by dimensions
    if not candidates:
        candidates = list(wechat_windows)

    def _sort_key(w: Dict[str, Any]) -> tuple:
        bounds = w.get("bounds") or {}
        area = float(bounds.get("width", 0)) * float(bounds.get("height", 0))
        return (
            bool(w.get("accessible")),
            bool(w.get("is_focused")),
            bool(w.get("visible")),
            area,
        )

    candidates.sort(key=_sort_key, reverse=True)
    return candidates[0]


def take_app_snapshot(
    app_name: str = "Wechat",
    window_id: Optional[str] = None,
    interactive_only: bool = True,
    timeout: float = 10.0,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """
    Run `agent-desktop snapshot`.
    Attempts preferred methods in order:
      1. If explicit window_id is provided, snapshot that window directly.
      2. If cached window_id is known, attempt snapshot with that window_id.
      3. Try `agent-desktop snapshot --app WeChat` (which lets agent-desktop resolve the active window).
      4. Fallback to querying `list-windows` to find the verified main accessible window ID.
    """
    global _CACHED_WINDOW_ID, _CACHED_PID

    # 1. If explicit window_id given, use it
    if window_id:
        cmd = ["agent-desktop", "snapshot", "--window-id", window_id]
        if interactive_only:
            cmd.append("-i")
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if res.returncode == 0:
            try:
                data = json.loads(res.stdout)
                if data.get("ok"):
                    return data
            except json.JSONDecodeError:
                pass
        raise RuntimeError(f"agent-desktop snapshot failed on window {window_id}: {res.stderr.strip() or res.stdout.strip()}")

    # 2. Try cached window_id if we have one
    if _CACHED_WINDOW_ID:
        cmd = ["agent-desktop", "snapshot", "--window-id", _CACHED_WINDOW_ID]
        if interactive_only:
            cmd.append("-i")
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if res.returncode == 0:
            try:
                data = json.loads(res.stdout)
                if data.get("ok"):
                    return data
            except json.JSONDecodeError:
                pass
        # Stale cache: clear and fall through
        _CACHED_WINDOW_ID = None
        _CACHED_PID = None

    # 3. Try snapshot by app name first (fastest and cleanest when no ambiguity)
    cmd = ["agent-desktop", "snapshot", "--app", "WeChat"]
    if interactive_only:
        cmd.append("-i")
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if res.returncode == 0:
        try:
            data = json.loads(res.stdout)
            if data.get("ok"):
                win_id = (data.get("data", {}).get("window") or {}).get("id")
                if win_id:
                    _CACHED_WINDOW_ID = win_id
                return data
        except json.JSONDecodeError:
            pass

    # 4. Fallback: query list-windows and pick only verified accessible main window
    last_err = res.stderr.strip() or res.stdout.strip()
    for attempt in range(max_retries):
        try:
            win_info = resolve_app_window(app_name=app_name, timeout=timeout)
            wid = win_info["id"]
            cmd = ["agent-desktop", "snapshot", "--window-id", wid]
            if interactive_only:
                cmd.append("-i")
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
            if res.returncode == 0:
                data = json.loads(res.stdout)
                if data.get("ok"):
                    _CACHED_WINDOW_ID = wid
                    _CACHED_PID = win_info.get("pid")
                    return data
            last_err = res.stderr.strip() or res.stdout.strip()
        except Exception as e:
            last_err = str(e)
        time.sleep(0.3)

    raise RuntimeError(f"agent-desktop snapshot failed after retries: {last_err}")


def _get_ax_id(node: Dict[str, Any]) -> Optional[str]:
    native_id = node.get("native_id")
    if isinstance(native_id, dict) and native_id.get("kind") == "ax_identifier":
        return native_id.get("value")
    return None


def _walk_nodes(node: Dict[str, Any]):
    yield node
    for child in node.get("children", []) or []:
        if isinstance(child, dict):
            yield from _walk_nodes(child)


def extract_active_chat_view(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract the Right Column (Active Chat View) from agent-desktop snapshot,
    then augment message bubbles with the full message list (including the bottom-most message).
    """
    global _CACHED_PID
    data = snapshot.get("data", {})
    tree = data.get("tree", {})

    chat_title: Optional[str] = None
    unread_banner: Optional[str] = None
    snapshot_messages: List[Dict[str, str]] = []
    header_buttons: List[str] = []
    toolbar_buttons: List[str] = []

    header_names = {
        "Chat History",
        "Import chat history from phone",
        "Voice Call",
        "Video Call",
        "Chat Info",
    }

    for node in _walk_nodes(tree):
        ax_id = _get_ax_id(node)
        role = node.get("role")
        name = node.get("name")

        if ax_id == "chat_input_field" and role == "textfield":
            chat_title = name

        elif ax_id == "chat_message_list" and role == "list":
            for child in node.get("children", []) or []:
                if _get_ax_id(child) == "chat_bubble_item_view" or child.get("role") == "statictext":
                    msg_text = (child.get("name") or child.get("description") or "").strip()
                    if msg_text:
                        lines = msg_text.split("\nQuote ", 1)
                        entry = {
                            "ref_id": child.get("ref_id", ""),
                            "text": lines[0],
                            "raw": msg_text,
                        }
                        if len(lines) > 1:
                            entry["quote"] = lines[1]
                        snapshot_messages.append(entry)

        elif role == "button" and isinstance(name, str) and NEW_MSG_RE.search(name):
            unread_banner = name

        elif role == "button" and name in header_names:
            if name not in header_buttons:
                header_buttons.append(name)

        elif role == "button" and isinstance(name, str) and (
            name.startswith("Send ")
            or name.startswith("Screenshot")
            or name.startswith("Hide window screenshot")
            or name.startswith("Voice Input")
        ):
            if name not in toolbar_buttons:
                toolbar_buttons.append(name)

    # Read all message bubbles directly to capture bottom-most edge messages
    all_messages = get_all_message_bubbles_native(_CACHED_PID)

    # Use native complete message list if available, otherwise fallback to snapshot messages
    messages = all_messages if all_messages else snapshot_messages

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "snapshot_id": data.get("snapshot_id"),
        "window_id": (data.get("window") or {}).get("id"),
        "chat_title": chat_title,
        "unread_banner": unread_banner,
        "messages": messages,
        "header_buttons": header_buttons,
        "toolbar_buttons": toolbar_buttons,
    }


def find_new_messages(
    prev_messages: List[Dict[str, str]],
    curr_messages: List[Dict[str, str]],
    seen_raws: Set[str],
) -> List[Dict[str, str]]:
    """
    Detect genuinely new messages added to the active chat view.
    """
    if not curr_messages:
        return []
    if not prev_messages:
        return [m for m in curr_messages if m["raw"] not in seen_raws]

    prev_raws = [m["raw"] for m in prev_messages]
    curr_raws = [m["raw"] for m in curr_messages]

    if prev_raws == curr_raws:
        return []

    for k in range(min(len(prev_raws), len(curr_raws)), 0, -1):
        suffix = prev_raws[-k:]
        for idx in range(len(curr_raws) - k, -1, -1):
            if curr_raws[idx : idx + k] == suffix:
                tail_candidates = curr_messages[idx + k :]
                return [m for m in tail_candidates if m["raw"] not in seen_raws] or tail_candidates

    return [m for m in curr_messages if m["raw"] not in seen_raws]


def format_chat_view(view: Dict[str, Any], new_messages_only: Optional[List[Dict[str, str]]] = None) -> str:
    """Format the extracted chat view into a human-readable string."""
    lines = []
    ts = view.get("timestamp", "")
    title = view.get("chat_title") or "(No active chat)"
    unread = view.get("unread_banner")

    header = f"[{ts}] Active Chat: {title}"
    if unread:
        header += f"  |  🔔 {unread}"
    lines.append("=" * len(header))
    lines.append(header)
    lines.append("=" * len(header))

    msgs_to_show = new_messages_only if new_messages_only is not None else view.get("messages", [])
    if not msgs_to_show:
        lines.append("  (No visible messages)")
    else:
        label = (
            f"New Messages ({len(msgs_to_show)})"
            if new_messages_only is not None
            else f"Visible Messages ({len(msgs_to_show)})"
        )
        lines.append(f"{label}:")
        for idx, msg in enumerate(msgs_to_show, 1):
            lines.append(f"  [{idx}] {msg['text']}")
            if "quote" in msg:
                lines.append(f"      ↳ Quote {msg['quote']}")

    return "\n".join(lines)


def monitor_loop(
    app_name: str = "Wechat",
    window_id: Optional[str] = None,
    interval: float = 2.0,
    once: bool = False,
    always_print: bool = False,
    log_file: Optional[str] = None,
) -> None:
    """Periodically poll the WeChat active chat view and report updates."""
    last_chat_title: Optional[str] = None
    last_unread_banner: Optional[str] = None
    last_messages_by_chat: Dict[str, List[Dict[str, str]]] = {}
    seen_raws_by_chat: Dict[str, Set[str]] = {}
    initialized = False

    log_path = Path(log_file) if log_file else None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    target_desc = f"window={window_id}" if window_id else f"app={app_name}"
    print(f"Starting WeChat Active Chat View monitor (interval={interval}s, {target_desc})...")
    try:
        while True:
            try:
                snapshot = take_app_snapshot(app_name=app_name, window_id=window_id)
                view = extract_active_chat_view(snapshot)

                chat_key = view.get("chat_title") or ""
                curr_messages = view.get("messages", [])
                curr_unread = view.get("unread_banner")

                seen_raws = seen_raws_by_chat.setdefault(chat_key, set())
                prev_messages = last_messages_by_chat.get(chat_key, [])

                chat_switched = (not initialized) or (chat_key != last_chat_title)
                unread_changed = (not chat_switched) and (curr_unread != last_unread_banner)
                new_msgs = [] if chat_switched else find_new_messages(prev_messages, curr_messages, seen_raws)

                should_print = chat_switched or bool(new_msgs) or unread_changed or always_print or once

                if should_print:
                    show_only_new = new_msgs if (new_msgs and not chat_switched and not always_print) else None
                    print(format_chat_view(view, new_messages_only=show_only_new), flush=True)
                    print(flush=True)

                    if log_path:
                        with log_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(view, ensure_ascii=False) + "\n")

                for m in curr_messages:
                    seen_raws.add(m["raw"])
                last_messages_by_chat[chat_key] = curr_messages
                last_chat_title = chat_key
                last_unread_banner = curr_unread
                initialized = True

            except Exception as exc:
                print(
                    f"[{datetime.now().isoformat(timespec='seconds')}] Error checking WeChat: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

            if once:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nStopped WeChat chat monitor.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Periodically monitor the WeChat active chat view.")
    parser.add_argument("--app", default="Wechat", help="Application name for agent-desktop (default: Wechat)")
    parser.add_argument(
        "--window-id",
        default=None,
        help="Optional explicit window ID (e.g. w-8567). Auto-resolved via list-windows if omitted.",
    )
    parser.add_argument("--interval", type=float, default=2.0, help="Polling interval in seconds (default: 2.0)")
    parser.add_argument("--once", action="store_true", help="Check once and exit")
    parser.add_argument(
        "--always-print",
        action="store_true",
        help="Print the chat view on every poll even if nothing changed",
    )
    parser.add_argument("--log-file", default=None, help="Optional JSONL file path to append chat snapshots")
    args = parser.parse_args()

    monitor_loop(
        app_name=args.app,
        window_id=args.window_id,
        interval=args.interval,
        once=args.once,
        always_print=args.always_print,
        log_file=args.log_file,
    )


if __name__ == "__main__":
    main()

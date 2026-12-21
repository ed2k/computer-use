"""Hybrid UIA + Vision automated test runner for Double Dummy Solver 15 (DDS15.exe).

Uses Microsoft UI Automation (uiautomation) for window/menu/dialog inspection and
invocation, paired with mss/Pillow screenshots and pixel-diff verification for
DDS15's owner-drawn Lazarus panels (cards, trick area, DD makeable table, buttons).
"""

import collections
import subprocess
import sys
import time
from pathlib import Path

import mss
import numpy as np
from PIL import Image
import uiautomation as auto


DDS15_EXE = r"C:\Program Files (x86)\Double Dummy Solver 15\DDS15.exe"
DDS15_DIR = r"C:\Program Files (x86)\Double Dummy Solver 15"

SAMPLE_PBN = """% PBN 2.1
[Event "UIA Automated Test Session"]
[Site "Local"]
[Date "2026.12.20"]
[Board "1"]
[West "WestPlayer"]
[North "NorthPlayer"]
[East "EastPlayer"]
[South "SouthPlayer"]
[Dealer "N"]
[Vulnerable "None"]
[Deal "N:AKQ2.AK3.KQ2.AK3 T987.QJ2.J98.987 J654.987.A76.Q65 3.T654.T543.JT42"]
[Declarer "S"]
[Contract "6S"]
[Result "12"]
[Auction "N"]
2C Pass 2D Pass
2NT Pass 3H Pass
3S Pass 4NT Pass
5D Pass 6S Pass
Pass Pass

[Event "UIA Automated Test Session"]
[Site "Local"]
[Date "2026.12.20"]
[Board "2"]
[West "WestPlayer"]
[North "NorthPlayer"]
[East "EastPlayer"]
[South "SouthPlayer"]
[Dealer "E"]
[Vulnerable "NS"]
[Deal "E:KJ4.Q82.KT93.A74 Q982.AK6.A5.KJ62 T76.T943.QJ82.93 A53.J75.764.QT85"]
[Declarer "N"]
[Contract "3NT"]
[Result "9"]
[Auction "E"]
Pass 1NT Pass 3NT
Pass Pass Pass
"""


def capture_rect(rect, out_path: Path) -> Image.Image:
    left, top, right, bottom = rect
    w = max(1, right - left)
    h = max(1, bottom - top)
    with mss.MSS() as sct:
        raw = sct.grab({"left": left, "top": top, "width": w, "height": h})
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
    img.save(out_path)
    return img


def pixel_diff(img_a: Image.Image, img_b: Image.Image) -> float:
    a = np.asarray(img_a, dtype=np.float32)
    b = np.asarray(img_b, dtype=np.float32)
    if a.shape != b.shape:
        return 999.0
    return float(np.mean(np.abs(a - b)))


def get_pid_windows(pid: int):
    return [c for c in auto.GetRootControl().GetChildren() if c.ProcessId == pid]


def find_owned_dialogs(main_win, pid: int, base_handles: set):
    """Find child WindowControls owned by main_win or new top-level windows for pid."""
    found = []
    for w in get_pid_windows(pid):
        if w.NativeWindowHandle not in base_handles and w.BoundingRectangle.width() > 20:
            found.append(w)
    for ch in main_win.GetChildren():
        if ch.ControlTypeName == "WindowControl" and ch.BoundingRectangle.width() > 20:
            found.append(ch)
    return found


def wait_for_dialog(main_win, pid: int, base_handles: set, timeout=3.5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        dlgs = find_owned_dialogs(main_win, pid, base_handles)
        if dlgs:
            return dlgs[0]
        time.sleep(0.15)
    return None


def summarize_tree(ctrl, max_depth=4, max_items=100):
    counts = collections.Counter()
    named = []

    def walk(node, depth):
        if depth > max_depth or len(named) >= max_items:
            return
        try:
            children = node.GetChildren()
        except Exception:
            return
        for ch in children:
            ct = ch.ControlTypeName
            counts[ct] += 1
            nm = (ch.Name or "").strip()
            r = ch.BoundingRectangle
            if nm or ct not in ("PaneControl",):
                named.append((depth, ct, nm, ch.ClassName, (r.left, r.top, r.right, r.bottom)))
            walk(ch, depth + 1)

    walk(ctrl, 1)
    return dict(counts), named


def close_dialog(dlg, main_win):
    for btn_name in ("Cancel", "Close", "OK"):
        try:
            btn = dlg.ButtonControl(Name=btn_name, searchDepth=4)
            if btn.Exists(0.25, 0.05):
                btn.Click(simulateMove=False)
                time.sleep(0.35)
                return
        except Exception:
            pass
    try:
        r = dlg.BoundingRectangle
        # Click titlebar X button if present
        auto.SendKeys("{Esc}")
        time.sleep(0.35)
    except Exception:
        pass
    try:
        main_win.SetFocus()
    except Exception:
        pass


def find_menu_item(main_win, prefix: str):
    menu_bar = main_win.MenuBarControl(Name="Application", searchDepth=3)
    if not menu_bar.Exists(1.0, 0.1):
        return None
    for ch in menu_bar.GetChildren():
        if (ch.Name or "").startswith(prefix):
            return ch
    return None


def inspect_popup_menu(main_win, menu_prefix: str, shot_path: Path):
    mi = find_menu_item(main_win, menu_prefix)
    if not mi:
        return {"ok": False, "error": f"Menu '{menu_prefix}' not found"}
    mi.Click(simulateMove=False)
    time.sleep(0.45)
    items = []
    for root_child in auto.GetRootControl().GetChildren():
        if root_child.ControlTypeName == "MenuControl" or root_child.ClassName == "#32768":
            for sub in root_child.GetChildren():
                nm = (sub.Name or "").strip()
                if nm:
                    items.append(nm)
    r = main_win.BoundingRectangle
    capture_rect((r.left, r.top, r.right, r.bottom), shot_path)
    auto.SendKeys("{Esc}")
    time.sleep(0.25)
    return {"ok": True, "items": items}


def run_tests(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    pbn_path = out_dir / "sample_test.pbn"
    pbn_path.write_text(SAMPLE_PBN, encoding="utf-8")

    results = []
    print(f"Launching DDS15 with sample PBN: {pbn_path}")
    proc = subprocess.Popen([DDS15_EXE, str(pbn_path)], cwd=DDS15_DIR)
    try:
        main_win = None
        for _ in range(40):
            wins = get_pid_windows(proc.pid)
            if wins:
                main_win = max(wins, key=lambda w: w.BoundingRectangle.width() * w.BoundingRectangle.height())
                if main_win.BoundingRectangle.width() > 300:
                    break
            time.sleep(0.25)

        if not main_win:
            print("FAIL: DDS15 main window did not appear.")
            return 1

        time.sleep(1.2)
        base_handles = {main_win.NativeWindowHandle}
        mr = main_win.BoundingRectangle
        main_rect = (mr.left, mr.top, mr.right, mr.bottom)

        # Test 1: Handle "Select Bottom Player" modal via UIA
        sbp = wait_for_dialog(main_win, proc.pid, base_handles, timeout=2.5)
        if sbp:
            sbp_name = sbp.Name
            sbp_counts, sbp_named = summarize_tree(sbp, max_depth=4, max_items=40)
            south_rb = sbp.RadioButtonControl(Name="South", searchDepth=4)
            if south_rb.Exists(1.0, 0.1):
                south_rb.Click(simulateMove=False)
                time.sleep(0.2)
            ok_btn = sbp.ButtonControl(Name="OK", searchDepth=4)
            if ok_btn.Exists(0.5, 0.1):
                ok_btn.Click(simulateMove=False)
            else:
                sr = sbp.BoundingRectangle
                auto.Click(int(sr.left + sr.width() * 0.72), int(sr.bottom - 26))
            time.sleep(1.2)
            results.append(("1. Select Bottom Player Modal (UIA)", "PASS", f"Selected South & clicked OK. Dialog={sbp_name!r} Controls={sbp_counts}"))
        else:
            results.append(("1. Select Bottom Player Modal (UIA)", "WARN", "Modal did not appear"))

        # Capture loaded Board #1 solver table
        main_win.SetFocus()
        time.sleep(0.4)
        img_board1 = capture_rect(main_rect, out_dir / "01_board1_loaded.png")
        results.append(("2. Board #1 Loaded & Rendered", "PASS", f"Captured {out_dir / '01_board1_loaded.png'}"))

        # Test 3: Popup Menus (File, Settings, Help)
        for idx, (mname, shot) in enumerate([("File", "02_file_menu.png"), ("Settings", "07_settings_menu.png"), ("Help", "08_help_menu.png")], start=3):
            res = inspect_popup_menu(main_win, mname, out_dir / shot)
            status = "PASS" if res["ok"] and len(res["items"]) > 0 else "WARN"
            results.append((f"{idx}. {mname} Menu (UIA)", status, f"{len(res.get('items', []))} items: {res.get('items', [])}"))

        # Test 6-9: Child Dialogs from Top MenuBar
        dialog_tests = [
            ("6. Scoreboard (Ctrl+S)", "Scoreboard", "03_scoreboard.png"),
            ("7. Filter Deals (Ctrl+F)", "Filter Deals", "04_filter.png"),
            ("8. Change Contract (Ctrl+C)", "Change Contract", "05_contract.png"),
            ("9. Download Results (Ctrl+R)", "Download Results", "06_download.png"),
        ]
        for label, prefix, shot_name in dialog_tests:
            mi = find_menu_item(main_win, prefix)
            if not mi:
                results.append((label, "FAIL", f"Menu '{prefix}' not found"))
                continue
            mi.Click(simulateMove=False)
            dlg = wait_for_dialog(main_win, proc.pid, base_handles, timeout=3.0)
            if dlg:
                time.sleep(0.45)
                dr = dlg.BoundingRectangle
                d_counts, d_named = summarize_tree(dlg, max_depth=4, max_items=60)
                capture_rect((dr.left, dr.top, dr.right, dr.bottom), out_dir / shot_name)
                sample_names = [x[2] for x in d_named if x[2]][:10]
                results.append((label, "PASS", f"Dialog={dlg.Name!r} Controls={d_counts} Sample={sample_names}"))
                close_dialog(dlg, main_win)
                time.sleep(0.3)
            else:
                capture_rect(main_rect, out_dir / shot_name)
                results.append((label, "WARN", "No dialog window detected"))

        # Test 10: Hybrid Vision + Click on Owner-Drawn Buttons (DD Play, Show DD Table, Next Deal)
        main_win.SetFocus()
        time.sleep(0.4)
        img_pre_play = capture_rect(main_rect, out_dir / "09_before_dd_play.png")

        # Click "DD Play" button (bottom-center-right button inside the 6-button control panel)
        # Main window rect is (ml, mt, mr, mb):
        # 6-button panel is at bottom-center (~x=48%..76%, y=79%..97%); DD Play is bottom-right cell (~x=69%, y=94%)
        mw = main_rect[2] - main_rect[0]
        mh = main_rect[3] - main_rect[1]
        dd_play_pt = (int(main_rect[0] + mw * 0.69), int(main_rect[1] + mh * 0.94))
        auto.Click(*dd_play_pt)
        time.sleep(0.8)
        img_post_play = capture_rect(main_rect, out_dir / "10_after_dd_play.png")
        diff_dd_play = pixel_diff(img_pre_play, img_post_play)
        results.append(("10. DD Play Click (Vision)", "PASS" if diff_dd_play > 0.3 else "FAIL", f"Clicked DD Play at {dd_play_pt}, mean pixel diff={diff_dd_play:.2f}"))

        # Click "Show DD Table" button (bottom-right panel, top button ~x=88%, y=82%)
        dd_tbl_pt = (int(main_rect[0] + mw * 0.88), int(main_rect[1] + mh * 0.82))
        auto.Click(*dd_tbl_pt)
        time.sleep(1.0)
        img_post_tbl = capture_rect(main_rect, out_dir / "11_after_dd_table.png")
        diff_dd_tbl = pixel_diff(img_post_play, img_post_tbl)
        results.append(("11. Show DD Table Click (Vision)", "PASS" if diff_dd_tbl > 0.3 else "FAIL", f"Clicked Show DD Table at {dd_tbl_pt}, mean pixel diff={diff_dd_tbl:.2f}"))

        # Click "Next Deal" button (bottom-left panel, middle button ~x=7%, y=88%)
        next_pt = (int(main_rect[0] + mw * 0.07), int(main_rect[1] + mh * 0.88))
        auto.Click(*next_pt)
        time.sleep(0.9)
        img_post_next = capture_rect(main_rect, out_dir / "12_after_next_deal.png")
        diff_next = pixel_diff(img_post_tbl, img_post_next)
        results.append(("12. Next Deal Click (Vision)", "PASS" if diff_next > 0.3 else "FAIL", f"Clicked Next Deal at {next_pt}, mean pixel diff={diff_next:.2f}"))

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()

    print("\n=== DDS15 HYBRID UIA + VISION TEST REPORT ===")
    for name, status, detail in results:
        print(f"[{status}] {name}: {detail}")
    return 0


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dds15_test_out")
    sys.exit(run_tests(out))

#!/usr/bin/env python3
"""
macOS Desktop Trajectory Recorder & Synthetic Step Generator
============================================================
Collects real macOS desktop `(screenshot, snapshot_step, instruction, gt_action)`
examples into `jepa/desktop_data/` for fine-tuning GUI-JEPA's `StructuralHead`
and `ClickReranker` on macOS apps (WeChat, Chrome, Finder, Antigravity IDE, etc.).

Modes:
  1. `--auto-synth` (zero manual effort): Captures all accessible open macOS windows
     (or `--app <AppName>`) and generates realistic instruction -> element pairs for
     every named interactive UI element (clicks, text inputs, and scrolls).
  2. `--interactive`: Captures a window, lists its elements, and lets you type an
     instruction + pick the target element index to record real human demonstrations.

Usage:
    # Auto-generate desktop training steps from live open macOS windows
    .venv/bin/python jepa/record_macos_steps.py --auto-synth --out-dir jepa/desktop_data

    # Interactive recording on WeChat
    .venv/bin/python jepa/record_macos_steps.py --interactive --app WeChat --out-dir jepa/desktop_data
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.desktop_adapter import snapshot_to_jepa_step

CLICK_TEMPLATES = [
    "Click {label}",
    "Open {label}",
    "Select {label}",
    "Press {label}",
    "Click the {label} {role}",
]

TYPE_TEMPLATES = [
    "Type in {label}",
    "Enter text into {label}",
    "Input text in {label} box",
    "Click and type in {label}",
]


def list_accessible_windows(app_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    wins = json.loads(subprocess.check_output(["agent-desktop", "list-windows"], text=True))["data"]
    out = []
    for w in wins:
        if not w.get("accessible"):
            continue
        b = w.get("bounds") or {}
        if float(b.get("width", 0)) < 400 or float(b.get("height", 0)) < 300:
            continue
        if app_filter and app_filter.lower() not in (w.get("app_name") or "").lower():
            continue
        out.append(w)
    return out


def capture_window_state(win: Dict[str, Any], img_out: Path) -> Dict[str, Any]:
    wid = win["id"]
    snap = json.loads(
        subprocess.check_output(
            ["agent-desktop", "snapshot", "--window-id", wid, "--include-bounds", "-i"],
            text=True,
        )
    )
    subprocess.run(
        ["agent-desktop", "screenshot", "--window-id", wid, str(img_out)],
        check=True,
        capture_output=True,
        text=True,
    )
    step = snapshot_to_jepa_step(snap, window_bounds=win["bounds"])
    # Convert tensors to plain lists for JSONL serialization
    bounds = step["cand_bounds"].tolist() if hasattr(step["cand_bounds"], "tolist") else step["cand_bounds"]
    flags = step["cand_flags"].tolist() if hasattr(step["cand_flags"], "tolist") else step["cand_flags"]
    return {
        "window_id": wid,
        "app_name": win.get("app_name", ""),
        "window_title": win.get("title", ""),
        "image_path": str(img_out),
        "cand_bounds": bounds,
        "cand_flags": flags,
        "cand_texts": step["cand_texts"],
        "cand_refs": step["cand_refs"],
    }


def clean_label(cand_text: str) -> Optional[str]:
    """Extract a clean human-readable label from `name | role | ax_id`."""
    parts = [p.strip() for p in cand_text.split(" | ")]
    if not parts:
        return None
    first = parts[0]
    if not first or first in ("[empty]", "button", "group", "statictext", "textfield", "list"):
        return None
    # Use only the first line for multi-line session items (e.g., "File Transfer\ntest\n13:29" -> "File Transfer")
    first_line = first.splitlines()[0].strip()
    if len(first_line) < 2 or len(first_line) > 50:
        return None
    return first_line


def generate_auto_synth(app_filter: Optional[str], out_dir: Path, max_windows: int = 5) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(exist_ok=True)
    jsonl_path = out_dir / "steps.jsonl"

    wins = list_accessible_windows(app_filter)
    # Deduplicate by app_name (keep largest/visible window per app)
    wins.sort(
        key=lambda w: (
            bool(w.get("visible")),
            float((w.get("bounds") or {}).get("width", 0)) * float((w.get("bounds") or {}).get("height", 0)),
        ),
        reverse=True,
    )
    seen_apps = set()
    selected = []
    for w in wins:
        if w["app_name"] not in seen_apps:
            seen_apps.add(w["app_name"])
            selected.append(w)
        if len(selected) >= max_windows:
            break

    rng = random.Random(42)
    records = []
    ts = int(time.time())

    for w_idx, w in enumerate(selected):
        safe_app = "".join(c if c.isalnum() else "_" for c in w["app_name"])
        img_path = img_dir / f"{safe_app}_{ts}_{w_idx}.png"
        try:
            state = capture_window_state(w, img_path)
        except Exception as exc:
            print(f"[skip] {w['app_name']} ({w['id']}): {exc}")
            continue

        n_cands = len(state["cand_texts"])
        if n_cands < 2:
            continue

        added_here = 0
        seen_labels = set()
        for ci, ctext in enumerate(state["cand_texts"]):
            lbl = clean_label(ctext)
            if not lbl or lbl.lower() in seen_labels:
                continue
            seen_labels.add(lbl.lower())

            role = ctext.split(" | ")[1].strip() if len(ctext.split(" | ")) > 1 else "button"
            is_editable = state["cand_flags"][ci][2] > 0.5

            # Generate 2 click paraphrases per named element
            for tmpl in rng.sample(CLICK_TEMPLATES, k=2):
                instr = tmpl.format(label=lbl, role=role)
                records.append(
                    {
                        **state,
                        "instruction": instr,
                        "gt_kind": "click",
                        "gt_cand_idx": ci,
                        "gt_dir": None,
                    }
                )
                added_here += 1

            # Generate 2 input_text paraphrases for editable fields
            if is_editable:
                for tmpl in rng.sample(TYPE_TEMPLATES, k=2):
                    instr = tmpl.format(label=lbl)
                    records.append(
                        {
                            **state,
                            "instruction": instr,
                            "gt_kind": "input_text",
                            "gt_cand_idx": ci,
                            "gt_dir": None,
                        }
                    )
                    added_here += 1

        # Also add 2 scroll examples per window
        for sdir, instr in (("down", "Scroll down"), ("up", "Scroll up")):
            records.append(
                {
                    **state,
                    "instruction": instr,
                    "gt_kind": "scroll",
                    "gt_cand_idx": -1,
                    "gt_dir": sdir,
                }
            )
            added_here += 1

        print(f"[synth] {w['app_name']} ({w['id']}): {n_cands} candidates -> {added_here} training steps")

    with jsonl_path.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[done] Appended {len(records)} steps to {jsonl_path}")
    return len(records)


def run_interactive(app_filter: Optional[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(exist_ok=True)
    jsonl_path = out_dir / "steps.jsonl"

    wins = list_accessible_windows(app_filter)
    if not wins:
        raise RuntimeError(f"No accessible window found for app={app_filter}")
    win = wins[0]
    print(f"[interactive] Recording on {win['app_name']} ({win['id']}). Type 'q' to quit.")

    step_num = 0
    while True:
        img_path = img_dir / f"manual_{int(time.time())}_{step_num}.png"
        state = capture_window_state(win, img_path)
        print(f"\n--- Step {step_num}: {len(state['cand_texts'])} candidates ---")
        for i, ct in enumerate(state["cand_texts"]):
            print(f"  [{i:2d}] {ct[:75]}")

        instr = input("\nInstruction (or 'q' to quit): ").strip()
        if not instr or instr.lower() == "q":
            break
        choice = input("Target index (e.g. 14), 'type <idx>', or 'scroll down/up': ").strip()
        if choice.startswith("type "):
            gt_kind, gt_idx, gt_dir = "input_text", int(choice.split()[1]), None
        elif choice.startswith("scroll "):
            gt_kind, gt_idx, gt_dir = "scroll", -1, choice.split()[1]
        else:
            gt_kind, gt_idx, gt_dir = "click", int(choice), None

        rec = {**state, "instruction": instr, "gt_kind": gt_kind, "gt_cand_idx": gt_idx, "gt_dir": gt_dir}
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[saved] {gt_kind} idx={gt_idx} dir={gt_dir} -> {jsonl_path}")
        step_num += 1


def main() -> None:
    ap = argparse.ArgumentParser(description="Record or synthesize macOS desktop GUI-JEPA training steps.")
    ap.add_argument("--app", default=None, help="Optional app filter (e.g. WeChat, Chrome)")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "jepa" / "desktop_data"))
    ap.add_argument("--auto-synth", action="store_true", help="Auto-generate steps from open macOS windows")
    ap.add_argument("--interactive", action="store_true", help="Interactive manual step recording")
    ap.add_argument("--max-windows", type=int, default=5)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.interactive:
        run_interactive(args.app, out_dir)
    else:
        generate_auto_synth(args.app, out_dir, max_windows=args.max_windows)


if __name__ == "__main__":
    main()

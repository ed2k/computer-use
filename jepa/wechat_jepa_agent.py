#!/usr/bin/env python3
"""
WeChat GUI-JEPA Agent Demo
==========================
Uses the borrowed GUI-JEPA pipeline (`jepa/gui_jepa`) + `agent-desktop` to:
  1. Read out the first two chat tabs in WeChat's Chats list.
  2. Use GUI-JEPA to find and open the "File Transfer" tab.
  3. Verify the active chat is "File Transfer", then type and send "test from jepa".
"""
from __future__ import annotations

import json
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.desktop_adapter import map_selected_action_to_ref, snapshot_to_jepa_step
from jepa.gui_jepa.actions import A_DIM, build_candidate_actions, kind_id
from jepa.gui_jepa.clip_text import CLIPTextEncoder
from jepa.gui_jepa.models import (
    CrossEncoderMatcher,
    DEFAULT_MATCHER,
    LatentPredictor,
    StructuralHead,
    load_encoder,
)
from jepa.gui_jepa.rankers import load_reranker, rerank_click
from jepa.gui_jepa.roi import batch_roi, roi_pool
from monitor_app_chat import extract_active_chat_view, resolve_app_window

ED = 1024
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class GuiJepaPolicy:
    def __init__(self, ckpt_root: Path, device: Optional[torch.device] = None):
        self.dev = device or pick_device()
        self.vit = load_encoder(str(ckpt_root / "encoder" / "encoder_1.pt"), device=self.dev)
        self.clip = CLIPTextEncoder(device=self.dev)
        self.predictor = LatentPredictor(
            embed_dim=ED, action_dim=A_DIM + ED, num_patches_side=14, depth=3
        ).to(self.dev)
        self.wm_head = StructuralHead(zdim=ED, cond_extra=A_DIM + ED).to(self.dev)
        self.matcher = CrossEncoderMatcher(
            self.dev, DEFAULT_MATCHER, lm_dir=str(ckpt_root / "policy" / "matcher_lm")
        ).to(self.dev)
        ck = torch.load(str(ckpt_root / "policy" / "heads.pt"), map_location=self.dev)
        self.wm_head.load_state_dict(ck["wm_head"])
        self.matcher.head.load_state_dict(ck["matcher_head"])
        self.predictor.load_state_dict(ck["predictor"])
        self.reranker = load_reranker(str(ckpt_root / "click_reranker"), self.dev)
        for m in (self.vit, self.predictor, self.wm_head, self.matcher, self.reranker):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def encode_screen(self, im: Image.Image, step: Dict[str, Any]) -> Dict[str, Any]:
        acts, metas = build_candidate_actions(step)
        x = torch.from_numpy(np.array(im.convert("RGB").resize((224, 224)))).permute(2, 0, 1).float() / 255.0
        x = ((x - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0).to(self.dev)
        feats = self.vit.forward_features(x)
        if feats.dim() == 3 and feats.size(1) == 197:
            feats = feats[:, 1:, :]
        z_t = feats[0]

        N = acts.size(0)
        rz = batch_roi(z_t.cpu(), metas, step["cand_bounds"]).to(self.dev)
        for j, m in enumerate(metas):
            if m.get("cand") is None:
                rz[j].zero_()
        acts_full = torch.cat([acts.to(self.dev), rz], dim=-1)

        z_preds = []
        for s in range(0, N, 16):
            e = min(N, s + 16)
            zp = z_t.unsqueeze(0) + self.predictor(
                z_t.unsqueeze(0).expand(e - s, -1, -1), acts_full[s:e]
            )
            z_preds.append(zp)
        z_pred = torch.cat(z_preds, dim=0)
        roi_pred = torch.stack(
            [
                roi_pool(z_pred[j], step["cand_bounds"][m["cand"]].tolist())
                if m.get("cand") is not None
                else z_pred[j].mean(0)
                for j, m in enumerate(metas)
            ]
        )
        return {
            "acts": acts,
            "metas": metas,
            "roi_pred": roi_pred,
            "glob_pred": z_pred.mean(1),
            "kinds": torch.tensor([kind_id(m) for m in metas], device=self.dev),
            "hv": torch.zeros(A_DIM + ED, device=self.dev),
            "elem_js": [
                j
                for j, m in enumerate(metas)
                if m.get("cand") is not None and m["cand"] < len(step["cand_texts"])
            ],
        }

    @torch.no_grad()
    def rank(self, goal: str, step: Dict[str, Any], enc: Dict[str, Any], allowed_kinds: Optional[set] = None) -> Tuple[int, torch.Tensor]:
        metas = enc["metas"]
        N = len(metas)
        goal_emb = self.clip.encode([goal])[0].to(self.dev)
        cond = torch.cat([goal_emb, enc["hv"]]).unsqueeze(0).expand(N, -1)
        scores = self.wm_head(enc["roi_pred"], enc["glob_pred"], cond, enc["kinds"]).float()

        ctexts = step["cand_texts"]
        elem_js = enc["elem_js"]
        if elem_js:
            ce = self.matcher(goal, [ctexts[metas[j]["cand"]] for j in elem_js]).float()
            scores = scores.clone()
            scores[torch.tensor(elem_js, device=self.dev)] += ce

        if allowed_kinds:
            masked = scores.clone()
            for j, m in enumerate(metas):
                if m["kind"] not in allowed_kinds:
                    masked[j] = -1e9
            argmax_idx = int(masked.argmax())
        else:
            argmax_idx = int(scores.argmax())

        final_idx = rerank_click(self.reranker, goal, scores, metas, argmax_idx, step, ctexts)
        return final_idx, scores


def take_snap_and_shot(wid: str) -> Tuple[Dict[str, Any], Image.Image]:
    snap = json.loads(
        subprocess.check_output(
            ["agent-desktop", "snapshot", "--window-id", wid, "--include-bounds"],
            text=True,
        )
    )
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        shot_path = tmp.name
    try:
        subprocess.run(
            ["agent-desktop", "screenshot", "--window-id", wid, shot_path],
            check=True,
            capture_output=True,
            text=True,
        )
        im = Image.open(shot_path).convert("RGB")
    finally:
        if os.path.exists(shot_path):
            os.remove(shot_path)
    return snap, im


def click_candidate(ref_id: str, bounds: Dict[str, float]) -> None:
    """Click element center via headed mouse-click (WeChat Qt ignores headless AXPress on session items)."""
    cx = int(bounds["x"] + bounds["width"] / 2)
    cy = int(bounds["y"] + bounds["height"] / 2)
    subprocess.run(
        ["agent-desktop", "mouse-click", "--headed", f"--xy={cx},{cy}"],
        check=True,
        capture_output=True,
        text=True,
    )


def focus_main_window(win_bounds: Dict[str, float]) -> None:
    """Click the right-side title bar of the main WeChat window so secondary popups don't overlap it."""
    tx = int(win_bounds["x"] + win_bounds["width"] - 200)
    ty = int(win_bounds["y"] + 20)
    subprocess.run(
        ["agent-desktop", "mouse-click", "--headed", f"--xy={tx},{ty}"],
        check=False,
        capture_output=True,
        text=True,
    )
    time.sleep(0.25)


def find_node_bounds(snap: Dict[str, Any], target_ref: str) -> Optional[Dict[str, float]]:
    def walk(n):
        if n.get("ref_id") == target_ref:
            return n.get("bounds")
        for c in n.get("children") or []:
            if isinstance(c, dict):
                r = walk(c)
                if r:
                    return r
        return None

    return walk(snap["data"]["tree"])


def scroll_session_list_to_top(win_bounds: Dict[str, float]) -> None:
    """Scroll WeChat's middle-column Chats list to the top so the first tabs are visible."""
    cx = int(win_bounds["x"] + 160)
    cy = int(win_bounds["y"] + 250)
    for _ in range(6):
        subprocess.run(
            ["agent-desktop", "mouse-wheel", "--headed", f"--x={cx}", f"--y={cy}", "--dy=80"],
            check=False,
            capture_output=True,
            text=True,
        )
        time.sleep(0.08)


def list_session_items(snap: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    list_bounds = None

    def walk(n):
        nonlocal list_bounds
        ax = (n.get("native_id") or {}).get("value") or ""
        if ax == "session_list" and n.get("bounds"):
            list_bounds = n["bounds"]
        if ax.startswith("session_item_") and n.get("bounds"):
            b = n["bounds"]
            cy = b["y"] + b["height"] / 2.0
            if b["height"] > 10 and b["width"] > 50:
                title = ax[len("session_item_") :]
                out.append({"title": title, "ref_id": n.get("ref_id"), "bounds": b, "cy": cy, "name": n.get("name", "")})
        for c in n.get("children") or []:
            if isinstance(c, dict):
                walk(c)

    walk(snap["data"]["tree"])
    if list_bounds:
        top = list_bounds["y"]
        bot = list_bounds["y"] + list_bounds["height"]
        out = [s for s in out if top <= s["cy"] <= bot]
    out.sort(key=lambda s: s["cy"])
    return out


def print_messages(label: str, view: Dict[str, Any]) -> None:
    print(f"\n==================== {label} ====================")
    print(f"Active Chat: {view.get('chat_title')}")
    if view.get("unread_banner"):
        print(f"Unread Banner: {view['unread_banner']}")
    msgs = view.get("messages", [])
    print(f"Visible Messages ({len(msgs)}):")
    for idx, m in enumerate(msgs, 1):
        print(f"  [{idx}] {m['text']}")
        if "quote" in m:
            print(f"      ↳ Quote {m['quote']}")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-tab", type=int, default=0, help="0-based index of first tab to read (0 or 1)")
    args = ap.parse_args()

    ckpt_root = REPO_ROOT / "jepa" / "checkpoints"
    win = resolve_app_window("WeChat")
    wid = win["id"]
    print(f"[info] WeChat window: {wid}, pid={win.get('pid')}")

    # Bring main WeChat window (w-266) cleanly above any secondary windows & scroll Chats to top
    focus_main_window(win["bounds"])
    scroll_session_list_to_top(win["bounds"])
    time.sleep(0.3)

    policy = GuiJepaPolicy(ckpt_root)
    print(f"[info] GUI-JEPA loaded on {policy.dev}")

    # Initial capture to see the first two chat tabs
    snap, im = take_snap_and_shot(wid)
    sessions = list_session_items(snap)
    first_two_titles = [s["title"] for s in sessions[:2]]
    print(f"[info] Top 4 visible tabs: {[s['title'] for s in sessions[:4]]}")

    # 1 & 2. Read out the first two tabs using JEPA to select each tab
    for tab_idx, tab_title in enumerate(first_two_titles):
        if tab_idx < args.start_tab:
            continue
        focus_main_window(win["bounds"])
        scroll_session_list_to_top(win["bounds"])
        time.sleep(0.25)
        snap, im = take_snap_and_shot(wid)
        step = snapshot_to_jepa_step(snap, window_bounds=win["bounds"], require_ref=False)
        enc = policy.encode_screen(im, step)

        goal = f"Click chat {tab_title}"
        idx, scores = policy.rank(goal, step, enc, allowed_kinds={"click"})
        kind, ref_id, meta = map_selected_action_to_ref(step, enc["metas"], idx)
        chosen_text = step["cand_texts"][meta["cand"]] if meta.get("cand") is not None else ""
        print(f"\n[jepa] Goal='{goal}' -> {kind} {ref_id} (score={scores[idx]:+.2f}) | {chosen_text[:60]}")

        cur_sessions = list_session_items(snap)
        matched_sess = next((s for s in cur_sessions if s["title"] == tab_title), None)
        if matched_sess:
            target_ref = matched_sess["ref_id"] or ""
            target_bounds = matched_sess["bounds"]
        else:
            print(f"[warn] Could not find tab {tab_title!r}; skipping.")
            continue

        click_candidate(target_ref, target_bounds)
        time.sleep(0.7)

        snap_after, _ = take_snap_and_shot(wid)
        view = extract_active_chat_view(snap_after)
        print_messages(f"Tab #{tab_idx + 1}: {tab_title}", view)

    # 3. Find and open File Transfer tab via GUI-JEPA
    focus_main_window(win["bounds"])
    scroll_session_list_to_top(win["bounds"])
    time.sleep(0.25)
    snap, im = take_snap_and_shot(wid)
    step = snapshot_to_jepa_step(snap, window_bounds=win["bounds"], require_ref=False)
    enc = policy.encode_screen(im, step)

    ft_goal = "Click File Transfer"
    ft_idx, ft_scores = policy.rank(ft_goal, step, enc, allowed_kinds={"click"})
    ft_kind, ft_ref, ft_meta = map_selected_action_to_ref(step, enc["metas"], ft_idx)
    ft_text = step["cand_texts"][ft_meta["cand"]] if ft_meta.get("cand") is not None else ""
    print(f"\n[jepa] Goal='{ft_goal}' -> {ft_kind} {ft_ref} (score={ft_scores[ft_idx]:+.2f}) | {ft_text[:60]}")

    ft_sess = next((s for s in list_session_items(snap) if s["title"] == "File Transfer"), None)
    if not ft_sess:
        raise RuntimeError(f"GUI-JEPA selected {ft_text!r} and File Transfer is not visible; aborting.")
    ft_ref = ft_sess["ref_id"] or ""
    ft_bounds = ft_sess["bounds"]

    click_candidate(ft_ref, ft_bounds)
    time.sleep(0.7)

    # Verify active chat is strictly File Transfer
    snap_ft, im_ft = take_snap_and_shot(wid)
    view_ft = extract_active_chat_view(snap_ft)
    print(f"[verify] Active chat after click: {view_ft.get('chat_title')!r}")
    if view_ft.get("chat_title") != "File Transfer":
        raise RuntimeError(f"Expected active chat 'File Transfer', got {view_ft.get('chat_title')!r}; aborting send.")

    # 4. Use GUI-JEPA to pick the input box in File Transfer and send "test from jepa"
    step_ft = snapshot_to_jepa_step(snap_ft, window_bounds=win["bounds"])
    enc_ft = policy.encode_screen(im_ft, step_ft)
    inp_goal = "Type test from jepa in File Transfer message box"
    inp_idx, inp_scores = policy.rank(inp_goal, step_ft, enc_ft, allowed_kinds={"input_text"})
    inp_kind, inp_ref, inp_meta = map_selected_action_to_ref(step_ft, enc_ft["metas"], inp_idx)
    inp_text = step_ft["cand_texts"][inp_meta["cand"]] if inp_meta.get("cand") is not None else ""
    print(f"[jepa] Goal='{inp_goal}' -> {inp_kind} {inp_ref} (score={inp_scores[inp_idx]:+.2f}) | {inp_text[:60]}")

    if not inp_ref or "chat_input_field" not in inp_text:
        raise RuntimeError(f"Expected chat_input_field, got {inp_text!r}; aborting send.")

    # Focus input, type message, and press Return to send
    inp_bounds = find_node_bounds(snap_ft, inp_ref)
    click_candidate(inp_ref, inp_bounds)
    time.sleep(0.3)

    res_type = subprocess.run(
        ["agent-desktop", "set-value", inp_ref, "test from jepa"],
        capture_output=True,
        text=True,
    )
    if res_type.returncode != 0 or not json.loads(res_type.stdout or "{}").get("ok"):
        subprocess.run(
            ["agent-desktop", "type", "--headed", inp_ref, "test from jepa"],
            check=True,
            capture_output=True,
            text=True,
        )
    time.sleep(0.3)

    # Press Return to send
    subprocess.run(
        ["agent-desktop", "press", "--headed", "--window-id", wid, "return"],
        check=True,
        capture_output=True,
        text=True,
    )
    time.sleep(0.8)

    # Verify the sent message in File Transfer
    snap_final, _ = take_snap_and_shot(wid)
    view_final = extract_active_chat_view(snap_final)
    print_messages("File Transfer (after sending)", view_final)


if __name__ == "__main__":
    main()

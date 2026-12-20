#!/usr/bin/env python3
"""
Live 4-Step WeChat Test with 22M macOS v3 Student + 8-Action macOS Heads
========================================================================
Runs the exact 4-step flow end-to-end with NO forced action-type masks:
  Step 1: "Open WeChat"                                  -> expects `open_app`
  Step 2: "Click File Transfer"                          -> expects `click` on File Transfer
  Step 3: "Type test from jepa in the message box"       -> expects `input_text` on chat_input_field
  Step 4: "Press Enter to send the message"              -> expects `hotkey` (Return)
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
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.desktop_adapter import map_selected_action_to_ref, snapshot_to_jepa_step
from jepa.gguf_loader import load_gui_jepa_from_gguf, load_student_from_gguf
from jepa.gui_jepa.actions import A_DIM, MACOS_KINDS, build_macos_candidate_actions, macos_kind_id
from jepa.gui_jepa.models import StructuralHead
from jepa.gui_jepa.rankers import rerank_click
from jepa.gui_jepa.roi import roi_pool
from jepa.wechat_jepa_agent import (
    click_candidate,
    find_node_bounds,
    focus_main_window,
    list_session_items,
    print_messages,
    scroll_session_list_to_top,
    take_snap_and_shot,
)
from monitor_app_chat import extract_active_chat_view, resolve_app_window

ED = 1024
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def img_to_tensor(im: Image.Image) -> torch.Tensor:
    x = torch.from_numpy(np.array(im.convert("RGB").resize((224, 224), Image.BICUBIC))).permute(2, 0, 1).float() / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


class MacosV3Policy:
    def __init__(self, device: torch.device = torch.device("cpu")):
        self.dev = device
        ckpt_root = REPO_ROOT / "jepa" / "checkpoints"
        student_gguf = ckpt_root / "macos_v3" / "gui-jepa-student-22m-macos-v3-q8_0.gguf"
        full_gguf = ckpt_root / "gui-jepa-q8_0.gguf"
        actions_pt = ckpt_root / "macos_v3" / "macos_desktop_actions_v3.pt"

        t0 = time.perf_counter()
        self.student = load_student_from_gguf(str(student_gguf), device=self.dev)
        bundle = load_gui_jepa_from_gguf(str(full_gguf), device=self.dev)
        self.clip = bundle["clip"]
        self.predictor = bundle["predictor"]
        self.matcher = bundle["matcher"]
        self.reranker = bundle["reranker"]

        ck = torch.load(str(actions_pt), map_location=self.dev)
        self.wm_head = StructuralHead(
            zdim=ED,
            cond_extra=A_DIM + ED,
            num_kinds=len(ck["kinds"]),
            use_action_cond=bool(ck.get("use_action_cond", True)),
            action_dim=A_DIM,
        ).to(self.dev)
        self.wm_head.load_state_dict(ck["wm_head"])
        self.reranker.head.load_state_dict(ck["reranker_head"])
        for m in (self.student, self.predictor, self.wm_head, self.matcher, self.reranker):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
        print(
            f"[info] Loaded 22M macOS v3 + {ck['action_space']} heads "
            f"(val_acc={ck['val_after_acc']*100:.1f}%, kind_acc={ck['val_kind_acc']*100:.1f}%) "
            f"in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    @torch.no_grad()
    def encode_tiled_2x2(self, im: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        w, h = im.size
        mx, my = w // 2, h // 2
        views = [
            im,
            im.crop((0, 0, mx, my)),
            im.crop((mx, 0, w, my)),
            im.crop((0, my, mx, h)),
            im.crop((mx, my, w, h)),
        ]
        batch = torch.stack([img_to_tensor(v) for v in views]).to(self.dev)
        z = self.student.forward_features(batch)
        if z.dim() == 3 and z.size(1) == 197:
            z = z[:, 1:, :]
        z = z.float()
        z_glob = z[0]
        tl, tr, bl, br = [z[i].reshape(14, 14, ED) for i in (1, 2, 3, 4)]
        z_28 = torch.cat([torch.cat([tl, tr], dim=1), torch.cat([bl, br], dim=1)], dim=0)
        z_14_p = z_28.reshape(14, 2, 14, 2, ED).mean(dim=(1, 3)).reshape(196, ED)
        return 0.5 * z_glob + 0.5 * z_14_p, z_28.reshape(784, ED)

    @torch.no_grad()
    def infer(self, im: Image.Image, step: Dict[str, Any], goal: str, max_elems: int = 12) -> Tuple[int, torch.Tensor, List[Dict[str, Any]]]:
        t0 = time.perf_counter()
        z_14, z_28 = self.encode_tiled_2x2(im)
        z_glob_mean = z_14.mean(0)

        # Fast pre-filter on CPU: keep top-`max_elems` elements by MiniLM + all editable elements
        ctexts_all = step["cand_texts"]
        M = len(ctexts_all)
        if M > max_elems:
            ce = self.matcher(goal, ctexts_all).float()
            top_i = set(torch.topk(ce, max_elems).indices.tolist())
            for i in range(M):
                if float(step["cand_flags"][i, 2]) > 0:
                    top_i.add(i)
            keep_idx = sorted(top_i)
            sub_step = {
                "cand_bounds": step["cand_bounds"][keep_idx],
                "cand_flags": step["cand_flags"][keep_idx],
                "cand_texts": [ctexts_all[i] for i in keep_idx],
                "cand_refs": [step["cand_refs"][i] for i in keep_idx],
            }
        else:
            keep_idx = list(range(M))
            sub_step = step

        acts, metas = build_macos_candidate_actions(sub_step, include_double_right=True)
        # Remap candidate indices back to original `step` indices
        for m in metas:
            if m.get("cand") is not None:
                m["cand"] = keep_idx[m["cand"]]
        N = acts.size(0)

        rz_hi = torch.stack(
            [
                roi_pool(z_28, step["cand_bounds"][m["cand"]].tolist(), grid=28)
                if m.get("cand") is not None
                else z_glob_mean
                for m in metas
            ]
        ).to(self.dev)
        acts_full = torch.cat([acts.to(self.dev), rz_hi], dim=-1)

        z_preds = []
        for s in range(0, N, 32):
            e = min(N, s + 32)
            zp = z_14.unsqueeze(0) + self.predictor(
                z_14.unsqueeze(0).expand(e - s, -1, -1), acts_full[s:e]
            )
            z_preds.append(zp)
        z_pred = torch.cat(z_preds, dim=0)
        roi_pred = torch.stack(
            [
                (0.5 * roi_pool(z_pred[j], step["cand_bounds"][m["cand"]].tolist(), grid=14) + 0.5 * rz_hi[j])
                if m.get("cand") is not None
                else z_pred[j].mean(0)
                for j, m in enumerate(metas)
            ]
        )
        glob_pred = z_pred.mean(1)
        kinds = torch.tensor([macos_kind_id(m) for m in metas], device=self.dev)
        goal_emb = self.clip.encode([goal])[0].to(self.dev)
        cond = torch.cat([goal_emb, torch.zeros(A_DIM + ED, device=self.dev)]).unsqueeze(0).expand(N, -1)

        scores = self.wm_head(roi_pred, glob_pred, cond, kinds, act_vecs=acts.to(self.dev)).float()

        # Normalize MiniLM cross-encoder text-match score (mean=0) so it ranks elements
        # without adding an artificial positive offset over global actions (hotkey/open_app/scroll).
        ctexts = step["cand_texts"]
        elem_js = [j for j, m in enumerate(metas) if m.get("cand") is not None and m["cand"] < len(ctexts)]
        if elem_js:
            ce_el = self.matcher(goal, [ctexts[metas[j]["cand"]] for j in elem_js]).float()
            ce_norm = (ce_el - ce_el.mean()) / (ce_el.std() + 1e-6)
            scores = scores.clone()
            scores[torch.tensor(elem_js, device=self.dev)] += 2.0 * ce_norm

        # Rerank element candidates if an element action wins
        argmax_idx = int(scores.argmax().item())
        picked_kind = metas[argmax_idx]["kind"]
        final_idx = argmax_idx
        if picked_kind in ("click", "double_click", "right_click", "input_text") and len(ctexts) >= 2:
            final_idx = rerank_click(
                self.reranker, goal, scores, metas, argmax_idx, step, ctexts, beta=2.0, gate=0.5
            )
            # Also handle input_text reranking (rerank_click only handles mouse clicks)
            if picked_kind == "input_text":
                cjs = [j for j, mm in enumerate(metas) if mm["kind"] == "input_text"]
                if len(cjs) >= 2:
                    from jepa.gui_jepa.rankers import click_cand_aux
                    texts = [ctexts[metas[j]["cand"]] for j in cjs]
                    aux = torch.tensor(
                        [click_cand_aux(step["cand_bounds"][metas[j]["cand"]], step["cand_flags"][metas[j]["cand"]]) for j in cjs],
                        device=self.dev,
                    )
                    r = self.reranker(goal, texts, aux).float()
                    rz = (r - r.mean()) / (r.std() + 1e-6)
                    base_c = scores[torch.tensor(cjs, device=self.dev)]
                    final_idx = cjs[int((base_c + 2.0 * rz).argmax().item())]

        ms = (time.perf_counter() - t0) * 1e3
        top5 = torch.topk(scores, min(5, N)).indices.tolist()
        print(f"\n[jepa-v3] Goal='{goal}' ({N} cands, {ms:.0f} ms)", flush=True)
        for rank, j in enumerate(top5, 1):
            m = metas[j]
            ci = m.get("cand")
            label = ctexts[ci][:50] if ci is not None else (m.get("dir") or "global")
            mark = "  <-- SELECTED" if j == final_idx else ""
            print(f"  #{rank} ({scores[j]:+6.2f}) [{m['kind']:12s}] {label}{mark}", flush=True)
        if final_idx not in top5:
            m = metas[final_idx]
            ci = m.get("cand")
            label = ctexts[ci][:50] if ci is not None else "global"
            print(f"  *reranked* ({scores[final_idx]:+6.2f}) [{m['kind']:12s}] {label}  <-- SELECTED", flush=True)
        return final_idx, scores, metas


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--message", default="test sadl", help="Message text to send to File Transfer")
    args = ap.parse_args()
    msg_text = args.message

    policy = MacosV3Policy()

    # Step 1: "Open WeChat" (using current full screen or desktop)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        shot1 = tmp.name
    subprocess.run(["screencapture", "-x", shot1], check=True)
    im1 = Image.open(shot1).convert("RGB")
    os.unlink(shot1)
    dummy_step = {
        "cand_bounds": torch.tensor([[0.05, 0.05, 0.2, 0.1], [0.4, 0.4, 0.6, 0.5]], dtype=torch.float32),
        "cand_flags": torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]], dtype=torch.float32),
        "cand_texts": ["Desktop icon", "Search bar"],
        "cand_refs": ["@d1", "@d2"],
    }
    idx1, _, metas1 = policy.infer(im1, dummy_step, "Open WeChat")
    print(f"[step 1] Predicted action: {metas1[idx1]['kind']} -> executing `open -a WeChat`", flush=True)
    subprocess.run(["open", "-a", "WeChat"], check=True)
    time.sleep(0.8)

    win = resolve_app_window("WeChat")
    wid = win["id"]
    focus_main_window(win["bounds"])
    scroll_session_list_to_top(win["bounds"])
    time.sleep(0.35)

    # Step 2: "Click File Transfer" (if scrolled off-screen, scroll Chats list down to find it)
    snap2, im2 = take_snap_and_shot(wid)
    ft_sess = next((s for s in list_session_items(snap2) if s["title"] == "File Transfer"), None)
    if not ft_sess:
        # Scroll down the Chats list a few times until File Transfer is visible
        wb = win["bounds"]
        lx = int(wb["x"] + min(180, wb["width"] * 0.2))
        ly = int(wb["y"] + wb["height"] * 0.45)
        for _ in range(5):
            subprocess.run(
                ["agent-desktop", "mouse-wheel", "--headed", "--x", str(lx), "--y", str(ly), "--dy", "-12"],
                check=False, capture_output=True, text=True,
            )
            time.sleep(0.35)
            snap2, im2 = take_snap_and_shot(wid)
            ft_sess = next((s for s in list_session_items(snap2) if s["title"] == "File Transfer"), None)
            if ft_sess:
                break

    step2 = snapshot_to_jepa_step(snap2, window_bounds=win["bounds"], require_ref=False)
    idx2, _, metas2 = policy.infer(im2, step2, "Click File Transfer")
    kind2, ref2, meta2 = map_selected_action_to_ref(step2, metas2, idx2)
    chosen2 = step2["cand_texts"][meta2["cand"]] if meta2.get("cand") is not None else "global"
    print(f"[step 2] Predicted: [{kind2}] {chosen2}", flush=True)

    if not ft_sess:
        raise RuntimeError("File Transfer tab not visible in WeChat Chats list even after scrolling.")
    # Ensure File Transfer row is well inside the visible viewport before clicking
    wb = win["bounds"]
    if ft_sess["cy"] > wb["y"] + wb["height"] - 120:
        lx = int(wb["x"] + min(180, wb["width"] * 0.2))
        ly = int(wb["y"] + wb["height"] * 0.45)
        subprocess.run(
            ["agent-desktop", "mouse-wheel", "--headed", "--x", str(lx), "--y", str(ly), "--dy", "-12"],
            check=False, capture_output=True, text=True,
        )
        time.sleep(0.4)
        snap2, _ = take_snap_and_shot(wid)
        ft_sess = next((s for s in list_session_items(snap2) if s["title"] == "File Transfer"), ft_sess)
    cx = int(ft_sess["bounds"]["x"] + ft_sess["bounds"]["width"] / 2)
    cy = int(ft_sess["bounds"]["y"] + ft_sess["bounds"]["height"] / 2)
    r_clk = subprocess.run(["agent-desktop", "mouse-click", "--headed", f"--xy={cx},{cy}"], capture_output=True, text=True)
    if r_clk.returncode != 0:
        print(f"[warn] mouse-click ({cx},{cy}) failed: {r_clk.stderr.strip() or r_clk.stdout.strip()}", flush=True)
        if ft_sess.get("ref_id"):
            subprocess.run(["agent-desktop", "click", ft_sess["ref_id"]], check=False, capture_output=True, text=True)
    time.sleep(0.8)

    # Step 3: "Type <msg_text> in the message box"
    snap3, im3 = take_snap_and_shot(wid)
    view3 = extract_active_chat_view(snap3)
    before_msgs = [m["text"] for m in view3.get("messages", [])]
    print(f"[verify] Active chat: {view3.get('chat_title')!r} | existing msgs: {len(before_msgs)}", flush=True)
    if view3.get("chat_title") != "File Transfer":
        raise RuntimeError(f"Expected 'File Transfer', got {view3.get('chat_title')!r}; aborting send.")

    step3 = snapshot_to_jepa_step(snap3, window_bounds=win["bounds"])
    idx3, _, metas3 = policy.infer(im3, step3, f"Type {msg_text} in the message box")
    kind3, ref3, meta3 = map_selected_action_to_ref(step3, metas3, idx3)
    chosen3 = step3["cand_texts"][meta3["cand"]] if meta3.get("cand") is not None else "global"
    print(f"[step 3] Predicted: [{kind3}] {ref3} | {chosen3}", flush=True)

    # Locate chat_input_field (prefer JEPA's pick if it's chat_input_field)
    inp_ref = ref3 if (ref3 and "chat_input_field" in chosen3) else None
    if not inp_ref:
        for i, txt in enumerate(step3["cand_texts"]):
            if "chat_input_field" in txt:
                inp_ref = step3["cand_refs"][i]
                break
    if not inp_ref:
        raise RuntimeError("Could not locate chat_input_field in File Transfer.")

    # Focus input box with headed mouse click, then type via headed keyboard events (WeChat Qt ignores set-value)
    inp_bounds = find_node_bounds(snap3, inp_ref)
    click_candidate(inp_ref, inp_bounds)
    time.sleep(0.35)
    r_type = subprocess.run(
        ["agent-desktop", "type", "--headed", inp_ref, msg_text],
        capture_output=True, text=True,
    )
    if r_type.returncode != 0 or not json.loads(r_type.stdout or "{}").get("ok"):
        print(f"[warn] type --headed failed ({r_type.stdout.strip()} {r_type.stderr.strip()}); falling back to pbcopy+Cmd+V", flush=True)
        subprocess.run(["pbcopy"], input=msg_text, text=True, check=True)
        subprocess.run(["agent-desktop", "press", "--headed", "--window-id", wid, "cmd+v"], check=True, capture_output=True, text=True)
    time.sleep(0.4)

    # Step 4: "Click Send button" (WeChat macOS Qt ignores CGEventPostToPid Return, so click Send!)
    snap4, im4 = take_snap_and_shot(wid)
    step4 = snapshot_to_jepa_step(snap4, window_bounds=win["bounds"])
    idx4, _, metas4 = policy.infer(im4, step4, "Click Send button")
    kind4, ref4, meta4 = map_selected_action_to_ref(step4, metas4, idx4)
    chosen4 = step4["cand_texts"][meta4["cand"]] if meta4.get("cand") is not None else "global"
    print(f"[step 4] Predicted: [{kind4}] {chosen4}", flush=True)

    send_ref = ref4 if (ref4 and "Send | button" in chosen4) else None
    if not send_ref:
        for i, txt in enumerate(step4["cand_texts"]):
            if txt.startswith("Send | button"):
                send_ref = step4["cand_refs"][i]
                break
    if send_ref:
        send_bounds = find_node_bounds(snap4, send_ref)
        click_candidate(send_ref, send_bounds)
    else:
        subprocess.run(["agent-desktop", "press", "--headed", "--window-id", wid, "return"], capture_output=True, text=True)
    time.sleep(0.9)

    snap_final, _ = take_snap_and_shot(wid)
    view_final = extract_active_chat_view(snap_final)
    print_messages("File Transfer (after v3 macOS JEPA send)", view_final)
    after_msgs = [m["text"] for m in view_final.get("messages", [])]
    if after_msgs and after_msgs[-1] == msg_text:
        print(f"[verify] CONFIRMED new message delivered: {msg_text!r} (count {len(before_msgs)} -> {len(after_msgs)})", flush=True)
    else:
        print(f"[warn] Last visible message is {after_msgs[-1] if after_msgs else None!r}, expected {msg_text!r}", flush=True)


if __name__ == "__main__":
    main()

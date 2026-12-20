# v4 Proposal: Single-Backbone ~19M YOLO-JEPA (Pure-Pixel macOS Computer Use)

> **Status:** Proposed next version after v3.5 (`gui-jepa-all-in-one-19m-macos-q8_0.gguf`, 18.28M).
> **Goal:** Eliminate dependency on macOS Accessibility (`agent-desktop snapshot`) for UI element discovery by attaching a lightweight **~0.4M anchor-free YOLO detection head** directly onto our shared `5.52M` ViT-Tiny JEPA backbone — keeping the **entire end-to-end pure-pixel computer-use stack under 20M parameters (~20 MB single offline Q8_0 GGUF)**.

---

## 1. Motivation: Why Integrate a YOLO Head Inside JEPA?

| Capability | v3.5 (18.28M All-in-One) | **v4 (18.7M YOLO-JEPA)** |
| :--- | :--- | :--- |
| **Native macOS apps with a11y** | Uses `agent-desktop snapshot` boxes | Works with OR without `agent-desktop` |
| **Opaque `<canvas>` / Games / Remote Desktop / Electron** | Needs uniform grid fallback (coarse) | **Native pixel-exact UI box proposals (`<2 ms`)** |
| **Vision forward passes per step** | 1 (`5.52M` ViT-Tiny) | **Still 1** (shared backbone — no separate YOLO CNN!) |
| **Total Parameters / GGUF Size** | `18.28M` (~20 MB) | **`~18.7M` (~20.5 MB)** |
| **CPU Latency (full step)** | `~100–150 ms` | **`~105–155 ms`** (`+2 ms` for box head) |

---

## 2. Architecture (Single Shared Vision Backbone)

```mermaid
flowchart TD
    IMG["Screenshot (2x2 tiled -> 5 x 224x224)"] --> VIT["5.52M ViT-Tiny JEPA Backbone (192-d)"]
    VIT --> GRID["Stitched 28x28 Visual Patch Grid (h_28) + 14x14 Global (h_14)"]

    GRID --> YOLO["Branch 1: Anchor-Free YOLO Box Head (~0.4M)\n2x Conv2d(192->192->5) + NMS"]
    YOLO --> BOXES["Proposed UI Boxes: (obj, x0, y0, x1, y1)\nTop-K clickable/editable regions (<2 ms)"]

    GOAL["User Step Instruction (Text)"] --> BERT["11.17M Shared BERT-Mini (256-d)"]
    BOXES --> ROI["ROI Pool h_28 over Proposed Boxes"]
    GRID --> ROI
    ROI --> PRED["0.97M 2-Layer TinyLatentPredictor (192-d)\nh_pred = h_14 + predictor(h_14, [act, roi])"]

    PRED --> HEAD["0.61M Action-Conditioned 8-Action Head\n(click, double_click, right_click, input_text,\nhotkey, scroll, open_app, wait)"]
    BERT --> HEAD
    HEAD --> OUT["Selected Action + Target (x, y) + z_pred Verification"]
```

### Parameter Budget (~18.7M Total)
1. **Shared Visual Encoder (`5.52M`):** Distilled native macOS `vit_tiny_patch16_224.augreg_in21k_ft_in1k` (`embed_dim=192, depth=12, heads=3`, SADL-regularized).
2. **Branch 1 — Anchor-Free YOLO UI Box Head (`~0.42M`):**
   - Input: `h_28` reshaped to `(B, 192, 28, 28)`.
   - Layers: `Conv2d(192, 192, 3, padding=1) -> GroupNorm -> SiLU -> Conv2d(192, 192, 3, padding=1) -> GroupNorm -> SiLU -> Conv2d(192, 6, 1)`.
   - Per-cell outputs (`28×28 = 784` spatial anchors):
     - `obj_logit`: probability that a UI element center falls in cell `(r, c)`
     - `edit_logit`: probability that the element is an editable text field (replaces `cand_flags[:, 2]`!)
     - `(dx, dy, log_w, log_h)`: normalized box center offset within cell + box width/height
   - Post-processing: sigmoid threshold (`obj > 0.25`) + lightweight torchvision NMS (`iou = 0.5`) → top `K ≤ 32` UI boxes in `<2 ms` on CPU.
3. **Branch 2 — Shared Text Encoder (`11.17M`):** `prajjwal1/bert-mini` (`H=256`).
4. **Branch 3 — Tiny World Model (`0.97M`):** 2-layer `TinyLatentPredictor` (`192-d`, `4` heads).
5. **Branch 4 — 8-Action macOS Policy Head (`0.61M`):** `proj_v`, `proj_t`, `act_proj`, `kind_head`, `elem_head` (optional when OCR/a11y labels are also present).

---

## 3. Training Plan (Colab T4, ~10 min)

### Datasets (Already Verified & Cached)
- **`OS-Copilot/OS-Atlas-data` (`desktop_domain/macos_images.zip` + `macos_splited.json`):** Thousands of native macOS screens with dense labeled UI element bounding boxes + `data_type` (`AXButton`, `AXTextField`, etc.) — ideal supervision for `(obj, edit, dx, dy, w, h)`!
- **`Writer/omniact` (`desktop` split):** 5,146 desktop multi-action tasks + UI element bounding boxes for joint box detection + 8-action macOS policy supervision.

### Multi-Task Loss
$$\mathcal{L}_{\text{v4}} = \underbrace{\mathcal{L}_{\text{focal}}(\text{obj}) + \lambda_{\text{box}}\,\mathcal{L}_{\text{GIoU+L1}}(\text{box}) + 0.5\,\mathcal{L}_{\text{BCE}}(\text{edit})}_{\text{YOLO UI Box Head}} + \underbrace{\mathcal{L}_{\text{CE}}(\text{action}) + 0.5\,\mathcal{L}_{\text{CE}}(\text{kind})}_{\text{JEPA 8-Action Policy}}$$

- **Stage A (Box Head Warmup, ~3 min on T4):** Freeze `visual` (already distilled on macOS), train `yolo_box_head` on all `OS-Atlas` macOS + `OmniAct` screens until box recall@32 ≥ `80%` (IoU ≥ 0.5).
- **Stage B (Joint Fine-Tuning, ~5 min on T4):** Unfreeze last 2 ViT-Tiny blocks (`lr=5e-5`) + `yolo_box_head` + `predictor` + `policy_heads` (`lr=5e-4`) so the visual features sharpen specifically for small macOS toolbar icons (`16×16`–`32×32 px`).

---

## 4. Dual-Mode Inference (Best of Both Worlds)
- **Pure-Pixel Mode (no `agent-desktop` needed):**
  `Screenshot → ViT-Tiny (h_28) → YOLO Box Head → Top-K UI boxes → JEPA 8-Action Policy → (action, x, y)`
  Works on opaque canvases, YouTube/Maps, remote VNC/RDP, games, and Electron apps.
- **Hybrid Mode (when `agent-desktop` or persistent Apple Vision OCR is available):**
  Merge/match YOLO visual boxes with any available a11y/OCR text labels and feed into `elem_head` for maximum precision on text-heavy apps (WeChat, Finder, IDE).

---

## 5. Next Implementation Steps (v4)
1. Add `TinyYoloBoxHead` (`~0.42M`) + `nms_decode()` to `jepa/tiny_jepa_20m.py`.
2. Create `jepa/colab_train_v4_yolo_jepa.py` training Stage A + Stage B on `OS-Atlas macOS` + `OmniAct` on Colab T4.
3. Export single offline Q8_0 GGUF: `jepa/checkpoints/macos_v4/gui-jepa-yolo-19m-macos-q8_0.gguf` (`~20.5 MB`).
4. Benchmark pure-pixel box recall (`IoU@0.5`) and end-to-end grounding on **Finder, YouTube, and Google Maps** with `agent-desktop snapshot` completely disabled!

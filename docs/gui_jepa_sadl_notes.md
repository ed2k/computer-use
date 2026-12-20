# GUI-JEPA + SADL Engineering Notes (macOS Desktop Adaptation)

This document summarizes the end-to-end work integrating **GUI-JEPA** ([`bcwang-sjtu/GUI-JEPA`](https://github.com/bcwang-sjtu/GUI-JEPA), MIT) and **SADL** ([`zju3dv/SADL`](https://github.com/zju3dv/SADL), MIT) into this `computer-use` repository for fast, lightweight macOS desktop GUI automation via `agent-desktop`.

- **Kaggle Dataset (Public Checkpoints, Distillation Data, Scripts & Docs):** https://www.kaggle.com/datasets/ed2ked2k/gui-jepa-sadl-distill-checkpoints
- **v4 YOLO-JEPA Architecture Proposal:** [v4_yolo_jepa_proposal.md](file:///Users/admin/Documents/GitHub/computer-use/docs/v4_yolo_jepa_proposal.md)
- **Project License:** [LICENSE](file:///Users/admin/Documents/GitHub/computer-use/LICENSE) (`MIT + NO CLAUDE License / MITNC-1.0`; upstream MIT notices preserved for `GUI-JEPA` and `SADL`).

---

## 1. Borrowed Core & Desktop Bridge (`jepa/`)

### What Was Borrowed from `bcwang-sjtu/GUI-JEPA` (MIT)
Only the platform-agnostic core modules were imported into `jepa/gui_jepa/` (with `jepa/LICENSE` preserved):
- `models.py` — Frozen ViT-L/16 JEPA encoder loader, 3-layer `LatentPredictor`, `StructuralHead`, and MiniLM `CrossEncoderMatcher`.
- `actions.py` — 16-d action vector encoding and candidate action enumeration (`click`, `input_text`, `scroll`, global navigation).
- `roi.py` — Patch-grid ROI pooling (`roi_pool`, `batch_roi`) over normalized `[0, 1]` element boxes.
- `rankers.py` — Type-gated `ClickReranker` combining MiniLM cross-encoder text matching with 11-d element geometry/actionability flags.
- `clip_text.py`, `text_utils.py`, `pretrain.py` — Cached frozen CLIP text encoder, text helpers, and `IJEPA` pretraining objective.

*(Excluded: AndroidControl TFRecord/proto parsers, dataset preprocessing scripts, and the Qwen2.5-VL-7B LoRA baseline.)*

### `agent-desktop` Bridge (`jepa/desktop_adapter.py`)
`snapshot_to_jepa_step()` converts `agent-desktop snapshot --include-bounds` JSON into GUI-JEPA's normalized tensors:
- `cand_bounds`: `(N, 4)` normalized `[x0, y0, x1, y1]` relative to window bounds.
- `cand_flags`: `(N, 4)` `[clickable, long_clickable, editable, scrollable]`.
- `cand_texts`: `name | role | ax_identifier` labels for MiniLM matching.
- `cand_refs`: `agent-desktop` `@ref` IDs mapped back by `map_selected_action_to_ref()`.

### Local Environment Notes (macOS `x86_64`)
Because PyTorch dropped `macosx_*_x86_64` wheels after `2.2.2`, `.venv` (Python 3.11 via `uv`) pins compatible versions in `jepa/requirements.txt`:
- `torch==2.2.2`, `torchvision==0.17.2`, `timm>=1.0`, `transformers>=4.45,<5.0` (`4.49.0`), `huggingface_hub>=0.25,<1.0`, `gguf>=0.17`.

---

## 2. Live WeChat Testing & macOS Quirks (`jepa/test_live_action_ranking.py`, `jepa/wechat_jepa_agent.py`)

### Zero-Shot Action Ranking (Pretrained `LilCC/GUI-JEPA` on WeChat `w-266`)
On 67 extracted WeChat UI elements (77 candidate actions):
- `"Click the Search box"` → **Exact hit** (`Search | textfield`, promoted from #3 to #1 by `ClickReranker`).
- `"Click Contacts"` → **Exact hit** (`Contacts | button`, #1 with score `+8.98`).
- `"Click File Transfer"` → **Exact hit** (`session_item_File Transfer`, score `+8.18`).
- `"Scroll down"` → **Action type hit** (`scroll dir=up`, reflecting AndroidControl's inverted finger-swipe convention).
- `"Open Chat History"` → Near miss (wide desktop chat-bubble `statictext` outscored `Chat History` under Android-trained heads).

### End-to-End WeChat Agent Run
`jepa/wechat_jepa_agent.py` successfully read the first two chat tabs (`mimi` and `ht`), used GUI-JEPA to locate and open `File Transfer`, verified `Active Chat == "File Transfer"`, typed and sent `"test from jepa"`, and confirmed delivery in the chat list.

**WeChat macOS Qt Quirks Handled:**
1. Headless `agent-desktop click <ref>` returns `ok: true` on Qt `session_item_*` without switching chats → use headed `agent-desktop mouse-click --headed --xy=<cx>,<cy>`.
2. Secondary WeChat popup windows (e.g. `w-2097`) can overlap the main window (`w-266`) → raise `w-266` by clicking its right-side title bar before interacting.
3. Taking a snapshot can shift WeChat's virtualized `session_list` or omit `available_actions` right after scrolling → scroll Chats list to top (`mouse-wheel --dy=80`) and use full snapshots (`require_ref=False`).

---

## 3. Single-File Q8_0 GGUF Packaging (`jepa/export_gguf.py`, `jepa/gguf_loader.py`, `jepa/verify_gguf.py`)

All 6 GUI-JEPA components (950 tensors, max name length 61 ≤ GGUF's 64-byte limit) plus all Hugging Face configs and tokenizer files were packed into one offline Q8_0 GGUF file (`jepa/checkpoints/gui-jepa-q8_0.gguf`), dropping the unused ~350 MB CLIP vision tower.

- **Quantization rule:** Large 2D weight matrices (`numel >= 4096`, `shape[-1] % 32 == 0`) → `Q8_0` (335/950 tensors). Biases, LayerNorms, positional embeddings, `patch_embed`, `logit_scale`, and `kind_bias` → kept `F32` (615/950 tensors).

| Metric | Original FP32 | Packaged Q8_0 GGUF |
| :--- | :--- | :--- |
| **Total Size** | 1,814.0 MB raw (~2.12 GB on disk w/ CLIP) | **496.8 MB** (**3.65× smaller**) |
| **ViT-L/16 Latent Cosine Similarity** | 1.000000 | **0.999949** |
| **Action Score MAE** | 0.0000 | **0.017 – 0.039** |
| **Top-1 Action Agreement** | — | **4 / 4 (100%)** |

---

## 4. 20M–22M Student Distillation with `zju3dv/SADL` on Colab T4

To shrink the 304M (`1.1 GB`) ViT-L/16 visual encoder into a ~20M CPU-friendly drop-in replacement (`(B, 196, 1024)` output), we borrowed the official MIT-licensed **Supply And Demand Loss** (`CanonicalCapacityMatching` + `GaussianQQRegularizer`) from `zju3dv/SADL` into `jepa/sadl/regularizers.py`.

### Distillation Objective
- **Student:** ViT-Small encoder (`embed_dim=384, num_heads=6`) → $H \in \mathbb{R}^{B \times 196 \times 384}$, followed by a `Linear(384,384) -> BatchNorm1d -> GELU -> Linear(384,1024)` projector → $Z \in \mathbb{R}^{B \times 196 \times 1024}$.
- **Loss:** $\mathcal{L} = \text{SmoothL1}(Z, T) + \alpha(1 - \cos(Z, T)) + \lambda_{\text{SADL}} \cdot \text{SADL}(H, \text{sg}(Z))$ where $T$ is the frozen 304M GUI-JEPA ViT-L/16 teacher target.
- **Note on SADL tensor layout:** `CanonicalCapacityMatching.forward(h_cls, projected_latents)` expects `h_cls` in `(B, T, D_h)` and `projected_latents` in `(T, B, D_z)`.
- **Compute:** Local Intel Mac MPS stalled >5 min on the initial teacher forward pass; running via **Colab CLI (`colab new --gpu T4`)** encoded 1,680–2,732 images in **23–41s** and finished 40 epochs in **~7 min**.

### Dataset Format (`jepa/checkpoints/student_20m/distill_data.pt`, 884 MB)
Saved for future offline fine-tuning and inspected with `jepa/view_distill_dataset.py` (local web UI with 14×14 teacher latent norm heatmaps):
- `x_train_u8`: `(1620, 3, 224, 224)` `uint8` RGB (`0–255`)
- `y_train_fp16`: `(1620, 196, 1024)` `float16` ViT-L/16 teacher patch tokens
- `x_val_u8`: `(60, 3, 224, 224)` `uint8`, `y_val_fp16`: `(60, 196, 1024)` `float16`
- `imagenet_mean` / `imagenet_std` for normalization

### v1 vs. v2 vs. v3 (Native macOS OS-Atlas) Distillation
- **v1 (`colab_train_20m.py`):** 20.43M (`depth=11`, random init), 600 ScreenSpot images, 40 epochs.
- **v2 (`colab_train_20m_v2.py`):** 22.21M (**DINO-pretrained `vit_small_patch16_224.dino`**, `depth=12`), **all 1,272 ScreenSpot screenshots + 60 local macOS `captures/`** (streamed directly to `224×224` to stay under Colab's 12.7 GB RAM), differential LR (`3e-4` backbone / `1e-3` projector), `SmoothL1 + 2× Cosine + SADL`, 40 epochs.
- **v3 (`colab_train_macos_v3.py`):** 22.21M DINO + SADL trained on **native macOS desktop screenshots** from [`OS-Copilot/OS-Atlas-data`](https://huggingface.co/datasets/OS-Copilot/OS-Atlas-data) (`desktop_domain/macos_images.zip`), using **3,240 train views** (full screen + `2×2` quadrant crops) + **120 held-out macOS val screens** for 30 epochs on Colab T4 (~6.5 min).
- **5.8M Tiny (`colab_train_5m_macos.py`):** 5.76M (**`vit_tiny_patch16_224.augreg_in21k_ft_in1k`**, `embed_dim=192, depth=12, heads=3`) + SADL on the **exact same 3,240 native macOS OS-Atlas views**, 35 epochs on Colab T4 (4.0 min).

| Metric | Teacher (304M ViT-L/16) | Student v1 (20M scratch) | Student v2 (22M ScreenSpot) | Student v3 (22M macOS) | **Student 5.8M (ViT-Tiny macOS)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Parameters** | 304M | 20.43M | 22.21M | 22.21M | **5.76M** (53× smaller) |
| **Size (Q8_0 GGUF)** | ~320 MB (1.1 GB FP32) | 21.9 MB | 23.7 MB | 23.74 MB | **6.46 MB** (3.7× smaller than v3) |
| **CPU Encode Latency** | ~380+ ms | 27 ms | 30 ms | 143.3 ms (cold/load) | **44.4 ms (3.23× faster than v3)** |
| **Held-Out Val Cosine** | 1.0000 | 0.7698 | 0.8928 | **0.9193** | **0.8861** (−0.033 vs. v3) |
| **Val SmoothL1 Loss** | 0.0000 | 0.7896 | 0.4693 | **0.3694** | **0.4831** |
| **Encoder Effective Rank (`H_erank`)** | — | 69.0 | 199.3 | 172.1 | **61.2** (out of 192 dim) |

### Controlled A/B Ablation: Does `zju3dv/SADL` Actually Help? (`jepa/ablation_sadl_colab.py`)
Same seed (`42`), same random init, same batch order, same 1,680 frozen teacher targets, 25 epochs each on Colab T4:

| Metric (Epoch 25) | Run A: **NO SADL** (`0.0`) | Run B: **WITH SADL** (`0.05`) | Delta (B − A) |
| :--- | ---: | ---: | ---: |
| **Val Cosine Similarity** | 0.6107 (best: 0.6123) | **0.6911** (best: **0.6928**) | **+0.0804** |
| **Val SmoothL1 Loss** | 1.0645 | **0.9438** | **−0.1206** |
| **Encoder Effective Rank (`H_erank`)** | 15.0 | **20.7** | **+5.7 (+38%)** |
| **Projector Effective Rank (`Z_erank`)** | 8.0 | **8.7** | **+0.7** |
| **Wall Time (25 epochs, T4)** | 148.3 s | 168.8 s | +13.8% |

**Conclusion:** Yes — even with a frozen non-collapsed teacher, SADL's Supply bridge fires immediately at Epoch 1 (`bridge=0.1667`, lifting `H_erank` from `1.7 → 2.6`) to prevent early rank bottleneck behind the BatchNorm projector, yielding **+0.0804 higher `val_cos`**, **−11.3% lower L1 error**, and **+38% higher encoder effective rank** at Epoch 25.

---

## 5. `2×2` Tiled High-Res Encoding & macOS Policy-Head Fine-Tuning

Even the 304M teacher missed some macOS desktop targets because the downstream policy heads (`StructuralHead`, `ClickReranker`) were trained on AndroidControl mobile screens and `224×224` blurs desktop UIs. Two upgrades addressed both bottlenecks:

1. **`2×2` Tiled High-Res Encoder (`jepa/tiled_encoder.py`):**
   - Batches `[global, TL, TR, BL, BR]` (5 × `224×224`) in one forward pass through the 22M v2 student.
   - Stitches the 4 quadrant outputs into a **`28×28` patch grid** (`448×448` effective resolution) for crisp `roi_pool(..., grid=28)` and blends its 2×2-pooled `14×14` map with the global view for `LatentPredictor`.
2. **macOS Step Recorder + Policy-Head Fine-Tuner (`jepa/record_macos_steps.py`, `jepa/finetune_desktop_heads.py`):**
   - Captured **262 macOS desktop steps** across Google Chrome (86), Brave Browser (102), Warp (8), and Antigravity IDE (66) — split 210 train / 52 held-out val.
   - Kept the 22M v2 student, CLIP, and MiniLM backbones frozen and fine-tuned only **`StructuralHead` + `ClickReranker.head`** (~1.2M params) for 30 epochs on CPU (110s).
   - **Held-out macOS Top-1 Accuracy:** **`55.8% → 88.5%`** (**+32.7 pts**), saved as an **8.49 MB** adapter (`jepa/checkpoints/desktop_heads/desktop_heads.pt`).
3. **Stage 2 Native macOS Grounding Fine-Tuning on `OS-Atlas-data` (`jepa/colab_train_macos_v3.py`):**
   - Fine-tuned `StructuralHead` + `ClickReranker.head` on **703 train / 177 held-out val** native macOS screens from `OS-Copilot/OS-Atlas-data` (`desktop_domain/macos_splited.json`) using `2×2` tiled v3 student features for 20 epochs on Colab T4.
   - **Held-out OS-Atlas macOS Top-1 Grounding Accuracy:**
     - Before fine-tuning (Android heads + v3 macOS student): `base = 87.6%`, `+reranker = 89.8%`
     - After 20 epochs fine-tuning: **`base = 91.0%`**, **`+reranker = 92.1%`**
   - Saved as `jepa/checkpoints/macos_v3/macos_desktop_heads_v3.pt` (8.5 MB).
4. **8-Action macOS Desktop Action-Space Adaptation (`jepa/colab_train_macos_actions.py`):**
   - Added native macOS desktop action space (`MACOS_KINDS`: `click`, `double_click`, `right_click`, `input_text`, `hotkey`, `scroll`, `open_app`, `wait`) in `jepa/gui_jepa/actions.py`, `models.py` (`StructuralHead(..., use_action_cond=True)` with `act_proj` + `kind_head`), and `rankers.py`.
   - Fine-tuned `StructuralHead(num_kinds=8, use_action_cond=True)` + `ClickReranker.head` on **Writer/omniact desktop** (`3,599` train / `614` val steps across `99` unique desktop screens, `2×2` tiled v3 student) on Colab T4.
   - **Held-out OmniAct Desktop Results (Action-Conditioned Head vs. Baseline Head):**
     - Overall Top-1 (exact action kind + exact target element/direction): **`5.4% → 69.7%`** (up from `45.0%` without `act_proj`/`kind_head`, **+24.7 pts**)
     - Action-Kind Accuracy: **`83.4%`** (peak `84.5%`)
     - Per-kind Top-1: `hotkey` **100%**, `scroll` **100%** (was 20%), `open_app` **100%**, `wait` **100%**, `right_click` **80.0%** (was 2.5%), `input_text` **77.6%**, `double_click` **65.0%** (was 0.0%), `click` **44.2%** (was 26.3%).
   - Saved as `jepa/checkpoints/macos_v3/macos_desktop_actions_v3.pt` (`action_space="macos_v2_actcond"`).
5. **All-in-One `18.28M` End-to-End Pipeline (`jepa/tiny_jepa_20m.py`, `jepa/colab_train_all_in_one_20m.py`):**
   - Replaced all 3 legacy backbones (`38.9M` predictor + `63M` CLIP + `2× 33M` MiniLM = `175M`) with a single shared **`11.17M` `prajjwal1/bert-mini`**, a **`0.97M` 2-layer `192-d` `TinyLatentPredictor`**, and **`0.61M`** 8-action/bi-encoder heads on top of our **`5.52M`** distilled native macOS ViT-Tiny encoder.
   - Packaged into a single offline **`20.49 MB` `Q8_0` GGUF** (`gui-jepa-all-in-one-19m-macos-q8_0.gguf`, tokenizer embedded): **`7 / 7 (100.0%)`** on the 8-action + exact target suite, cold-loads in `~0.7–2.0 s` on Intel CPU.
6. **v4 / v4b Single-Backbone `18.65M` YOLO-JEPA (`jepa/colab_train_v4_yolo_jepa.py`, `jepa/colab_train_v4_stageb_unfreeze.py`):**
   - Attached a **`0.37M` anchor-free `TinyYoloBoxHead`** directly onto JEPA's shared `28×28` visual feature grid (`h_28`), eliminating the need for `agent-desktop snapshot` on opaque `<canvas>` / remote-desktop / non-accessible apps.
   - **Stage A (frozen ViT, 50 epochs on 1,200 OS-Atlas macOS + 99 OmniAct desktop screens):** `val_R@48 (IoU≥0.50) = 35.9%`, `(IoU≥0.30) = 51.3%`.
   - **Stage B (unfrozen ViT blocks 10–11 + `norm` + `0.15×` feature-anchor loss, 25 epochs in 58.4s on T4):** `val_R@48 (IoU≥0.50)` lifted to **`38.7%`** (`+2.8 pts`), `(IoU≥0.30)` lifted to **`52.5%`**, with `anchor_cos = 0.9987` and **`7 / 7 (100.0%)`** 8-action accuracy preserved.
   - **CPU Benchmark (Without YOLO vs. With YOLO v4b):** `+1.92 MB` (`20.49 → 22.41 MB` offline GGUF), **`12.0 ms`** for `32` pure-pixel UI boxes, zero accuracy regression.

---

## 6. File Inventory & Quick Commands

### Key Files
- **Core & Adapters:** `jepa/gui_jepa/`, `jepa/sadl/`, `jepa/desktop_adapter.py`, `jepa/student_jepa.py`, `jepa/tiled_encoder.py`, `jepa/tiny_jepa_20m.py`
- **GGUF Packaging & Loading:** `jepa/export_gguf.py`, `jepa/gguf_loader.py`, `jepa/verify_gguf.py`
- **Training & Recording:** `jepa/colab_train_20m.py`, `jepa/colab_train_20m_v2.py`, `jepa/colab_train_macos_v3.py`, `jepa/colab_train_macos_actions.py`, `jepa/colab_train_5m_macos.py`, `jepa/colab_train_all_in_one_20m.py`, `jepa/colab_train_v4_yolo_jepa.py`, `jepa/colab_train_v4_stageb_unfreeze.py`, `jepa/ablation_sadl_colab.py`, `jepa/record_macos_steps.py`, `jepa/finetune_desktop_heads.py`
- **Demos & Tools:** `jepa/demos/` (`demo1_icon_grounding.py`, `demo1_live_finder_clicks.py`, `demo2_action_verifier.py`, `demo3_finder_8actions.py`, `demo4_semantic_watcher.py`, `benchmark_yolo_vs_no_yolo.py`), `jepa/inspect_around_mouse.py`, `jepa/run_wechat_v3_macos.py`, `jepa/view_distill_dataset.py`
- **Saved Weights (gitignored under `jepa/checkpoints/`, public weights mirrored on [Kaggle](https://www.kaggle.com/datasets/ed2ked2k/gui-jepa-sadl-distill-checkpoints)):**
  - `gui-jepa-q8_0.gguf` (496.8 MB — full 6-component pipeline)
  - `student_20m/gui-jepa-student-20m-v2-q8_0.gguf` (23.7 MB — 22M DINO+SADL encoder, ScreenSpot)
  - `student_20m/student_20m_v2_best.pt` (85 MB — v2 pre-quantization FP32 weights)
  - `student_20m/distill_data.pt` (884 MB — 1,680 cached `(image, teacher_latent)` pairs)
  - `desktop_heads/desktop_heads.pt` (8.49 MB — macOS-adapted policy heads, local apps)
  - `macos_v3/gui-jepa-student-22m-macos-v3-q8_0.gguf` (23.74 MB — 22M DINO+SADL encoder, native macOS OS-Atlas)
  - `macos_v3/student_22m_macos_v3_best.pt` (85 MB — v3 pre-quantization FP32 weights)
  - `macos_v3/macos_desktop_heads_v3.pt` (8.5 MB — v3 macOS-adapted policy heads, 92.1% OS-Atlas val Top-1)
  - `macos_v3/macos_desktop_actions_v3.pt` (9.0 MB — action-conditioned 8-action macOS desktop heads on OmniAct, 69.7% overall Top-1 / 83.4% action-kind acc)
  - `macos_5m/gui-jepa-student-5m-macos-q8_0.gguf` (6.46 MB — 5.76M ViT-Tiny + SADL native macOS encoder, `val_cos=0.8861`, 3.23× faster on CPU than 22M)
  - `macos_5m/student_5m_macos_best.pt` (22 MB — 5.76M FP32 pre-quantization weights)
  - `macos_all_in_one_19m/gui-jepa-all-in-one-19m-macos-q8_0.gguf` (20.49 MB — 18.28M all-in-one offline macOS JEPA, 7/7 8-action benchmark)
  - `macos_all_in_one_19m/tiny_jepa_19m_macos_best.pt` (70 MB — 18.28M FP32 weights)
  - `macos_v4_yolo/gui-jepa-yolo-19m-macos-v4b-q8_0.gguf` (22.41 MB — 18.65M single-backbone YOLO-JEPA Stage B, 12 ms pure-pixel boxes, 7/7 8-action benchmark)
  - `macos_v4_yolo/tiny_yolo_jepa_19m_macos_v4b_best.pt` (71 MB — v4b FP32 weights)

### Common Commands
```bash
# View the 1,680-image distillation dataset + 14x14 teacher heatmaps
.venv/bin/python jepa/view_distill_dataset.py --port 8765

# Dry-run action ranking on any live macOS window
.venv/bin/python jepa/test_live_action_ranking.py --app WeChat --instructions "Click the Search box" "Open Chat History"

# Record more macOS desktop steps (auto or interactive) and re-fine-tune the 8.5 MB desktop heads
.venv/bin/python jepa/record_macos_steps.py --auto-synth --app WeChat
.venv/bin/python jepa/finetune_desktop_heads.py --epochs 30

# Re-export full GUI-JEPA pipeline to Q8_0 or Q4_0 GGUF
.venv/bin/python jepa/export_gguf.py --quant q8_0
```

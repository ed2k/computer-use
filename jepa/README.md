# GUI-JEPA Modules (`jepa/`)

Borrowed and adapted from [bcwang-sjtu/GUI-JEPA](https://github.com/bcwang-sjtu/GUI-JEPA)
under the **MIT License** (see [`LICENSE`](LICENSE)).

## What Was Borrowed (`jepa/gui_jepa/`)

Only the platform-agnostic core modules were imported:

| File | Purpose |
| :--- | :--- |
| `gui_jepa/models.py` | Frozen ViT-L/16 JEPA encoder loader (`load_encoder`, `extract_patch_tokens`), `LatentPredictor`, `StructuralHead`, and MiniLM `CrossEncoderMatcher` |
| `gui_jepa/actions.py` | 16-d action encoding (`encode_action`) and candidate action enumeration (`build_candidate_actions`) |
| `gui_jepa/roi.py` | 14×14 ViT patch-grid ROI pooling (`roi_pool`, `batch_roi`) over normalized element bounding boxes |
| `gui_jepa/rankers.py` | Type-gated `ClickReranker` combining MiniLM cross-encoder text matching with 11-d geometry/flag features |
| `gui_jepa/clip_text.py` | Cached frozen `CLIPTextEncoder` (`openai/clip-vit-base-patch32`) |
| `gui_jepa/text_utils.py` | Argument extraction, n-gram span generation, action history formatting, and text matching |
| `gui_jepa/pretrain.py` | `IJEPA` self-supervised masked latent pretraining objective (for optional desktop screenshot pretraining) |

### What Was Excluded
- `gui_jepa/data/androidcontrol.py` & `scripts/preprocess/` (AndroidControl TFRecord / proto-specific pipelines)
- `baselines/qwen25vl_sft/` (Qwen2.5-VL-7B LoRA reference training scripts)

## Desktop Bridge (`jepa/desktop_adapter.py`)

`desktop_adapter.py` converts `agent-desktop snapshot --include-bounds` JSON into the
normalized `step` dictionary (`cand_bounds`, `cand_flags`, `cand_texts`, `cand_refs`)
required by `gui_jepa.actions`, `gui_jepa.roi`, and `gui_jepa.rankers`:

```python
import json, subprocess
from jepa.desktop_adapter import snapshot_to_jepa_step, map_selected_action_to_ref
from jepa.gui_jepa.actions import build_candidate_actions

snap = json.loads(subprocess.check_output(
    ["agent-desktop", "snapshot", "--window-id", "w-8567", "--include-bounds", "-i"],
    text=True,
))
step = snapshot_to_jepa_step(snap)
action_vecs, metas = build_candidate_actions(step)
```

## Pretrained Checkpoints & Setup

Pretrained checkpoints (encoder trained on 189K mobile + desktop screenshots, policy,
span ranker, and click reranker) are available on Hugging Face:
- `https://huggingface.co/LilCC/GUI-JEPA`

Install the core dependencies:
```bash
pip install -r jepa/requirements.txt
```

> **Note on Domain Gap:** The encoder in `LilCC/GUI-JEPA` was pretrained on both mobile and
> desktop screenshots, while the downstream policy and click reranker were trained on
> AndroidControl. For macOS desktop workflows (e.g., WeChat), the ViT-JEPA encoder, ROI pooling,
> action encoding, and `ClickReranker` / `IJEPA` architecture are directly reusable, though
> fine-tuning the policy/reranker heads on desktop trajectories will give the best accuracy.

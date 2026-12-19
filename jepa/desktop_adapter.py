"""Adapter bridging `agent-desktop snapshot --include-bounds` JSON to GUI-JEPA inputs.

Converts an `agent-desktop` accessibility tree + window bounds into the normalized
candidate tensors (`cand_bounds`, `cand_flags`, `cand_texts`, `cand_refs`) expected
by `gui_jepa.actions.build_candidate_actions`, `gui_jepa.roi.batch_roi`, and
`gui_jepa.rankers.ClickReranker`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


EDITABLE_ROLES = {"textfield", "textarea", "combobox", "searchfield"}
CLICKABLE_ROLES = {
    "button", "link", "menuitem", "tab", "checkbox", "radio", "switch",
    "listitem", "statictext", "textfield", "textarea", "combobox", "searchfield",
}
SCROLLABLE_ROLES = {"list", "scrollarea", "table", "outline", "webarea"}


def _walk(node: Dict[str, Any]):
    yield node
    for child in node.get("children") or []:
        if isinstance(child, dict):
            yield from _walk(child)


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def snapshot_to_jepa_step(
    snapshot: Dict[str, Any],
    window_bounds: Optional[Dict[str, float]] = None,
    require_ref: bool = True,
) -> Dict[str, Any]:
    """Convert an `agent-desktop snapshot --include-bounds` payload to a GUI-JEPA step dict.

    Args:
        snapshot: Parsed JSON output from `agent-desktop snapshot --include-bounds [-i]`.
        window_bounds: Optional `{"x", "y", "width", "height"}` of the target window.
            If omitted, inferred from the root tree node's `bounds`.
        require_ref: If True, only include elements that have a `ref_id`.

    Returns:
        Dict with keys:
          - `cand_bounds`: list of `[x0, y0, x1, y1]` normalized to `[0, 1]` (or torch.Tensor if torch is installed)
          - `cand_flags`: list of `[clickable, long_clickable, editable, scrollable]`
          - `cand_texts`: list of descriptive strings (`name | role | ax_identifier`)
          - `cand_refs`: list of `agent-desktop` `@ref` IDs matching each candidate index
          - `window_bounds`: the `(wx, wy, ww, wh)` used for normalization
    """
    data = snapshot.get("data", snapshot)
    tree = data.get("tree", {})

    wb = window_bounds or tree.get("bounds") or {}
    wx = float(wb.get("x", 0.0))
    wy = float(wb.get("y", 0.0))
    ww = max(1.0, float(wb.get("width", 1.0)))
    wh = max(1.0, float(wb.get("height", 1.0)))

    bounds_list: List[List[float]] = []
    flags_list: List[List[float]] = []
    texts_list: List[str] = []
    refs_list: List[Optional[str]] = []

    for node in _walk(tree):
        ref_id = node.get("ref_id")
        if require_ref and not ref_id:
            continue

        b = node.get("bounds")
        if not isinstance(b, dict):
            continue
        bw = float(b.get("width", 0.0))
        bh = float(b.get("height", 0.0))
        if bw <= 0.0 or bh <= 0.0:
            continue

        bx = float(b.get("x", 0.0))
        by = float(b.get("y", 0.0))
        x0 = _clamp01((bx - wx) / ww)
        y0 = _clamp01((by - wy) / wh)
        x1 = _clamp01((bx + bw - wx) / ww)
        y1 = _clamp01((by + bh - wy) / wh)
        if x1 <= x0 or y1 <= y0:
            continue

        role = (node.get("role") or "").lower()
        actions = set(node.get("available_actions") or [])
        clickable = 1.0 if ("Click" in actions or role in CLICKABLE_ROLES) else 0.0
        long_clickable = 1.0 if "RightClick" in actions else 0.0
        editable = 1.0 if ("SetValue" in actions or role in EDITABLE_ROLES) else 0.0
        scrollable = 1.0 if ("Scroll" in actions or role in SCROLLABLE_ROLES) else 0.0

        name = (node.get("name") or node.get("description") or "").strip()
        ax_id = ((node.get("native_id") or {}).get("value") or "").strip()
        parts = [p for p in (name, role, ax_id) if p]
        cand_text = " | ".join(parts) if parts else "[empty]"

        bounds_list.append([x0, y0, x1, y1])
        flags_list.append([clickable, long_clickable, editable, scrollable])
        texts_list.append(cand_text)
        refs_list.append(ref_id)

    try:
        import torch

        cand_bounds: Any = (
            torch.tensor(bounds_list, dtype=torch.float32)
            if bounds_list
            else torch.zeros((0, 4), dtype=torch.float32)
        )
        cand_flags: Any = (
            torch.tensor(flags_list, dtype=torch.float32)
            if flags_list
            else torch.zeros((0, 4), dtype=torch.float32)
        )
    except ImportError:
        cand_bounds = bounds_list
        cand_flags = flags_list

    return {
        "cand_bounds": cand_bounds,
        "cand_flags": cand_flags,
        "cand_texts": texts_list,
        "cand_refs": refs_list,
        "window_bounds": (wx, wy, ww, wh),
    }


def map_selected_action_to_ref(
    step: Dict[str, Any],
    metas: List[Dict[str, Any]],
    action_idx: int,
) -> Tuple[str, Optional[str], Dict[str, Any]]:
    """Map a GUI-JEPA candidate action index back to an `agent-desktop` ref_id and metadata."""
    meta = metas[action_idx]
    cand_idx = meta.get("cand")
    ref_id = None
    if cand_idx is not None and 0 <= cand_idx < len(step["cand_refs"]):
        ref_id = step["cand_refs"][cand_idx]
    return meta["kind"], ref_id, meta

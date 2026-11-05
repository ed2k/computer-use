import json
import subprocess
import re

shot_path = "/Users/admin/.gemini/antigravity/brain/adff2e6c-8d59-4cad-a0f0-dafc83aeef69/scratch/test_pipeline.png"
res = subprocess.run(["swift", "vision_ocr.swift", shot_path], capture_output=True, text=True, check=True)
items = json.loads(res.stdout)

# Author labels:
# 1. x is between 750 and 775 (strict left alignment of sender nickname in WeChat desktop)
# 2. width is relatively short (< 280)
# 3. height is small (< 35)
# 4. text does not contain punctuation typical of sentences: comma, question mark, colon at end, etc.
author_items = []
for it in items:
    if 750 <= it["x"] <= 775 and 150 <= it["y"] <= 1400:
        if it["w"] < 250 and it["h"] < 35:
            txt = it["text"].strip()
            # Must not be a sentence or quote
            if not any(c in txt for c in ["，", "。", "？", "！", "”", "“", "：", ":"]):
                author_items.append(it)

print("CLEAN AUTHOR LABELS:")
for a in author_items:
    print(f"  y={a['y']:.1f}: {a['text']}")

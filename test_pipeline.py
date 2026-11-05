import json
import subprocess
import re

# 1. Take screenshot
shot_path = "/Users/admin/.gemini/antigravity/brain/adff2e6c-8d59-4cad-a0f0-dafc83aeef69/scratch/test_pipeline.png"
subprocess.run(["agent-desktop", "screenshot", "--window-id", "w-8567", shot_path], check=True)

# 2. Run vision OCR
res = subprocess.run(["swift", "vision_ocr.swift", shot_path], capture_output=True, text=True, check=True)
items = json.loads(res.stdout)

# Filter items in chat area
# Senders are around x in [745, 785]
senders = [it for it in items if 745 <= it["x"] <= 785 and 150 <= it["y"] <= 1400]

# All other text in chat area (bubbles)
bubbles = [it for it in items if it["x"] >= 745 and 150 <= it["y"] <= 1400]

# For each bubble, find closest sender above it
# (sender.y < bubble.y and bubble.y - sender.y < 350)
print("Detected Senders:")
for s in senders:
    print(f"  y={s['y']:.1f}: {s['text']}")


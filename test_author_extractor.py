import json
import re
import subprocess

def get_chat_authors_via_vision(img_path):
    res = subprocess.run(["swift", "vision_ocr.swift", img_path], capture_output=True, text=True)
    if res.returncode != 0:
        return []
    items = json.loads(res.stdout)
    
    # Filter text candidates in chat pane
    # Left messages: sender name starts around x: 740 - 820, right above the bubble
    # Height of sender label is small: 15 <= h <= 35, width <= 250
    # Chat column x is in [700, 1550], y is in [140, 1350]
    author_candidates = []
    bubble_candidates = []
    
    for it in items:
        x, y, w, h = it["x"], it["y"], it["w"], it["h"]
        txt = it["text"].strip()
        if not txt:
            continue
        if 700 <= x <= 1550 and 140 <= y <= 1400:
            # Check if it looks like an author header (x near 760, above bubble, short line)
            # Author labels in WeChat desktop: avatar is at x ~ 670-730, name is at x ~ 750-780
            if 740 <= x <= 800 and w < 300 and not any(k in txt for k in ["http", "Quote", "new message", "：", ": "]):
                author_candidates.append(it)
            bubble_candidates.append(it)
            
    return author_candidates, bubble_candidates

auths, bubbles = get_chat_authors_via_vision("/Users/admin/.gemini/antigravity/brain/adff2e6c-8d59-4cad-a0f0-dafc83aeef69/scratch/wechat_realtime.png")
print("AUTHOR CANDIDATES:")
for a in auths:
    print(f"y={a['y']:.1f}, x={a['x']:.1f}: {a['text']}")

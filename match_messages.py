import json

# Load items
items = json.load(open("test_ocr.json")) if False else None
import subprocess
res = subprocess.run(["swift", "vision_ocr.swift", "/Users/admin/.gemini/antigravity/brain/adff2e6c-8d59-4cad-a0f0-dafc83aeef69/scratch/wechat_realtime.png"], capture_output=True, text=True)
items = json.loads(res.stdout)

# Known messages from AXTitle
ax_messages = [
    "不可能啊！你要真是两年前开始买的，几乎所有AI基础设施、芯片和Hyperscalers 都涨了不少，很多都几倍不止。\nQuote JDV32's message: 08年是抄底啊。刚刚学着买了一点点，那时候买的还留着呢。比如dow chemical，非常不错。现在是买trump的term，结果涨幅快跌光光了。",
    "要看怎么定义“差”，晋惠帝和隋炀帝，谁是更差的皇帝？\nQuote 焦巍-制33's message: 比特朗普还差的总统美国史无前例，也希望后无来者吧",
    "比他更无耻、更腐败、更道德败坏、更自私自利，败选后要么说大选作弊，要么把锅全甩飞的总统还有吗？\nQuote 孙大千's message: 要看怎么定义“差”，晋惠帝和隋炀帝，谁是更差的皇帝？"
]

# Find the y-coordinates of the first line of each message
# Message 1 starts with "不可能啊！你要真是两年前开始买的" -> y around 331
# Message 2 starts with "要看怎么定义“差”" -> y around 730
# Message 3 starts with "比他更无耻、更腐败" -> y around 1020

# Filter candidates for authors:
# Author labels are strictly at x around 760 (+-15), right above a bubble (e.g. y = bubble_y - (20 to 80))
candidates = [it for it in items if 750 <= it["x"] <= 775 and 150 <= it["y"] <= 1400]
print("STRICT SENDER LABEL CANDIDATES (x in [750, 775]):")
for c in candidates:
    print(f"y={c['y']:.1f}, x={c['x']:.1f}: {c['text']}")


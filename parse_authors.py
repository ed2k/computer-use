import json
import subprocess
import sys
import re

swift_code = '''
import Cocoa
import Vision

let args = CommandLine.arguments
guard args.count > 1 else { exit(1) }
let imagePath = args[1]

guard let nsImage = NSImage(contentsOfFile: imagePath),
      let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    exit(1)
}

let width = CGFloat(cgImage.width)
let height = CGFloat(cgImage.height)

let request = VNRecognizeTextRequest { request, error in
    guard let observations = request.results as? [VNRecognizedTextObservation] else { return }
    var results: [[String: Any]] = []
    for obs in observations {
        if let top = obs.topCandidates(1).first {
            let box = obs.boundingBox
            // Vision normalized origin is bottom-left, convert to top-left pixel coords
            let pxX = box.origin.x * width
            let pxY = (1.0 - box.origin.y - box.size.height) * height
            let pxW = box.size.width * width
            let pxH = box.size.height * height
            results.append([
                "text": top.string,
                "confidence": top.confidence,
                "x": pxX,
                "y": pxY,
                "w": pxW,
                "h": pxH
            ])
        }
    }
    if let data = try? JSONSerialization.data(withJSONObject: results, options: []) {
        print(String(data: data, encoding: .utf8) ?? "[]")
    }
}
request.recognitionLanguages = ["zh-Hans", "zh-Hant", "en-US"]
request.recognitionLevel = .accurate

let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
try? handler.perform([request])
'''

with open("vision_ocr.swift", "w") as f:
    f.write(swift_code)

res = subprocess.run(["swift", "vision_ocr.swift", "/Users/admin/.gemini/antigravity/brain/adff2e6c-8d59-4cad-a0f0-dafc83aeef69/scratch/wechat_now2.png"], capture_output=True, text=True)
items = json.loads(res.stdout.strip())
print(f"Total recognized text blocks: {len(items)}")

# Filter to Right Column (x > 0.38 * width)
# Image width: 1658, height: 1634
right_items = [it for it in items if it["x"] >= 1658 * 0.38 and it["y"] <= 1634 * 0.75]
right_items.sort(key=lambda it: it["y"])
for it in right_items:
    print(f"y={int(it['y'])} x={int(it['x'])}: {it['text']}")

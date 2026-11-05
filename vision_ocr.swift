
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

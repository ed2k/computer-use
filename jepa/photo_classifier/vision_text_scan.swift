import Foundation
import CoreGraphics
import ImageIO
import Vision

// Fast multi-threaded Apple Vision OCR scanner for photo classification.
// Reads image paths (from a file list or CLI args) and outputs one JSON object per line:
//   {"path": "...", "ok": true, "lines": [{"text": "...", "conf": 0.95, "x": ..., "y": ..., "w": ..., "h": ...}], "ms": 42}
//
// Compile:
//   swiftc -O jepa/photo_classifier/vision_text_scan.swift -o jepa/photo_classifier/vision_text_scan_bin

struct OCRLine: Encodable {
    let text: String
    let conf: Float
    let x: Double
    let y: Double
    let w: Double
    let h: Double
}

struct ScanResult: Encodable {
    let path: String
    let ok: Bool
    let lines: [OCRLine]
    let ms: Double
    let error: String?
}

func loadThumbnailCGImage(path: String, maxPixels: Int) -> CGImage? {
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else {
        return nil
    }
    let opts: [CFString: Any] = [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceCreateThumbnailWithTransform: true,
        kCGImageSourceShouldCacheImmediately: true,
        kCGImageSourceThumbnailMaxPixelSize: maxPixels
    ]
    if let thumb = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) {
        return thumb
    }
    return CGImageSourceCreateImageAtIndex(src, 0, nil)
}

func scanImage(path: String, maxPixels: Int, fastMode: Bool, prefilter: Bool, langCorrection: Bool) -> ScanResult {
    let t0 = CFAbsoluteTimeGetCurrent()
    guard let cgImage = loadThumbnailCGImage(path: path, maxPixels: maxPixels) else {
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return ScanResult(path: path, ok: false, lines: [], ms: ms, error: "failed_to_load")
    }

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])

    if prefilter {
        var hasTextBox = false
        let detReq = VNDetectTextRectanglesRequest { req, _ in
            if let obs = req.results as? [VNTextObservation], !obs.isEmpty {
                hasTextBox = true
            }
        }
        try? handler.perform([detReq])
        if !hasTextBox {
            let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            return ScanResult(path: path, ok: true, lines: [], ms: ms, error: nil)
        }
    }

    var lines: [OCRLine] = []
    var scanErr: String? = nil

    let request = VNRecognizeTextRequest { req, err in
        if let err = err {
            scanErr = err.localizedDescription
            return
        }
        guard let obsList = req.results as? [VNRecognizedTextObservation] else { return }
        for obs in obsList {
            if let top = obs.topCandidates(1).first {
                let s = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
                if s.isEmpty { continue }
                let b = obs.boundingBox
                lines.append(OCRLine(
                    text: s,
                    conf: top.confidence,
                    x: Double(b.origin.x),
                    y: Double(1.0 - b.origin.y - b.size.height),
                    w: Double(b.size.width),
                    h: Double(b.size.height)
                ))
            }
        }
    }
    request.recognitionLevel = fastMode ? .fast : .accurate
    request.usesLanguageCorrection = langCorrection
    if !fastMode {
        request.recognitionLanguages = ["zh-Hans", "en-US"]
    } else {
        request.recognitionLanguages = ["en-US"]
    }
    request.minimumTextHeight = 0.015

    do {
        try handler.perform([request])
    } catch {
        scanErr = error.localizedDescription
    }

    let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
    return ScanResult(path: path, ok: scanErr == nil, lines: lines, ms: ms, error: scanErr)
}

func parseArgs() -> (paths: [String], workers: Int, maxPixels: Int, fastMode: Bool, prefilter: Bool, langCorrection: Bool) {
    var paths: [String] = []
    var listFile: String? = nil
    var workers = 6
    var maxPixels = 1024
    var fastMode = false
    var prefilter = false
    var langCorrection = false

    var i = 1
    let args = CommandLine.arguments
    while i < args.count {
        let a = args[i]
        if a == "--list" && i + 1 < args.count {
            listFile = args[i + 1]
            i += 2
        } else if a == "--workers" && i + 1 < args.count {
            workers = max(1, Int(args[i + 1]) ?? 6)
            i += 2
        } else if a == "--max-pixels" && i + 1 < args.count {
            maxPixels = max(320, Int(args[i + 1]) ?? 1024)
            i += 2
        } else if a == "--fast" {
            fastMode = true
            i += 1
        } else if a == "--prefilter" {
            prefilter = true
            i += 1
        } else if a == "--lang-correction" {
            langCorrection = true
            i += 1
        } else {
            paths.append(a)
            i += 1
        }
    }

    if let lf = listFile {
        if lf == "-" {
            while let line = readLine() {
                let p = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if !p.isEmpty { paths.append(p) }
            }
        } else if let content = try? String(contentsOfFile: lf, encoding: .utf8) {
            for line in content.split(whereSeparator: \.isNewline) {
                let p = String(line).trimmingCharacters(in: .whitespacesAndNewlines)
                if !p.isEmpty { paths.append(p) }
            }
        }
    }
    return (paths, workers, maxPixels, fastMode, prefilter, langCorrection)
}

let cfg = parseArgs()
if cfg.paths.isEmpty {
    fputs("Usage: vision_text_scan_bin [--list paths.txt | -] [--workers 6] [--max-pixels 1024] [--prefilter] [--lang-correction] [--fast] [img1 img2 ...]\n", stderr)
    exit(1)
}

let outLock = NSLock()
let sem = DispatchSemaphore(value: cfg.workers)
let group = DispatchGroup()
let queue = DispatchQueue(label: "vision.ocr.pool", attributes: .concurrent)
let encoder = JSONEncoder()

for path in cfg.paths {
    sem.wait()
    group.enter()
    queue.async {
        defer {
            sem.signal()
            group.leave()
        }
        autoreleasepool {
            let res = scanImage(path: path, maxPixels: cfg.maxPixels, fastMode: cfg.fastMode, prefilter: cfg.prefilter, langCorrection: cfg.langCorrection)
            outLock.lock()
            if let data = try? encoder.encode(res), let str = String(data: data, encoding: .utf8) {
                FileHandle.standardOutput.write((str + "\n").data(using: .utf8)!)
            }
            outLock.unlock()
        }
    }
}

group.wait()

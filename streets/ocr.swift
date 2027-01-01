// Reads the lettering in every .jpg of a folder, as it is, with the text recognition built into macOS.
//
//     swiftc -O ocr.swift -o ocr && ./ocr FOLDER
//
// Each line of the output is one piece of text: the file, the left, top, right and bottom of its
// box as shares of the picture's size from its top left corner, and up to three readings, best
// first, with a | between them.

import Foundation
import Vision

let folder = URL(fileURLWithPath: CommandLine.arguments[1])
let images = try FileManager.default
  .contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
  .filter { $0.pathExtension == "jpg" }
  .sorted { $0.path < $1.path }
var failed = false
for image in images {
  // Vision holds on to a lot of memory until the pool is emptied.
  autoreleasepool {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["en-US"]
    request.usesLanguageCorrection = false  // names would be "corrected" away
    request.minimumTextHeight = 0
    do {
      try VNImageRequestHandler(url: image).perform([request])
    } catch {
      FileHandle.standardError.write("\(image.lastPathComponent): \(error)\n".data(using: .utf8)!)
      failed = true
      return
    }
    for found in request.results ?? [] {
      let box = found.boundingBox  // counts up from the bottom
      let texts = found.topCandidates(3).map { $0.string }
      let fields = [
        image.lastPathComponent, "\(box.minX)", "\(1 - box.maxY)", "\(box.maxX)",
        "\(1 - box.minY)", texts.joined(separator: "|"),
      ]
      print(fields.joined(separator: "\t"))
    }
  }
}
exit(failed ? 1 : 0)

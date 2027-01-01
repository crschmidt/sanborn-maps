// Reads the lettering next to pipes, using the text recognition built into macOS.
//
//     swiftc -O water/ocr.swift -o FOLDER/ocr
//     FOLDER/ocr STRIPS > text.tsv
//
// Each line of the output is one piece of text: the file, how far to turn it to read the text (0 or
// 180), how sure the recognition is (0 to 1), where the middle of the text is, and the text itself.
// Positions are shares of the picture's size, from its top left corner. A label can be the right way
// up from either side of its pipe, and the recognition reads it either way.

import Foundation
import Vision

let images = try FileManager.default
  .contentsOfDirectory(
    at: URL(fileURLWithPath: CommandLine.arguments[1]), includingPropertiesForKeys: nil
  )
  .filter { $0.pathExtension == "jpg" }
  .sorted { $0.path < $1.path }

for image in images {
  // Vision holds on to a lot of memory until the pool is emptied.
  try autoreleasepool {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["en-US"]
    request.usesLanguageCorrection = false
    request.customWords = ["PIPE", "FIRE", "SERVICE"]
    try VNImageRequestHandler(url: image).perform([request])
    for found in request.results ?? [] {
      guard let text = found.topCandidates(1).first else { continue }
      let turn = found.topLeft.x > found.topRight.x ? "180" : "0"
      let box = found.boundingBox
      let y = 1 - box.midY  // Vision counts up from the bottom
      let numbers = [Double(text.confidence), box.midX, y].map { String(format: "%.4f", $0) }
      print(([image.lastPathComponent, turn] + numbers + [text.string]).joined(separator: "\t"))
    }
  }
}

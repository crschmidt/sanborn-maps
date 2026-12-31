// Reads the lettering in a folder of images, using the text recognition built into macOS.
//
//     swift buildings/ocr.swift atlases/cambridge/buildings/work/notes > atlases/cambridge/buildings/work/notes/text.tsv
//
// Every .jpg is read four times, a quarter turn apart, because the map's lettering runs in every
// direction. Each line of the output is one piece of text: the file, how far it was turned, how
// sure the recognition is (0 to 1), where the middle of the text is, and the text itself. The
// position is a share of the turned image's width and height, from its top left corner.
//
// To go faster, run several copies that each take a share of the files, such as 0 4, 1 4, 2 4
// and 3 4 after the folder, and give each its own output file.

import Foundation
import Vision

let turns: [(degrees: Int, orientation: CGImagePropertyOrientation)] = [
  (0, .up), (90, .right), (180, .down), (270, .left),
]
let expectedWords = [
  "SPIRE", "TOWER", "STEEPLE", "EAVES", "CHURCH", "CHAPEL", "BELFRY", "CLOCK", "CUPOLA",
]

func readText(in image: URL, orientation: CGImagePropertyOrientation) throws
  -> [VNRecognizedTextObservation]
{
  let request = VNRecognizeTextRequest()
  request.recognitionLevel = .accurate
  request.recognitionLanguages = ["en-US"]
  request.usesLanguageCorrection = false  // names and abbreviations would be "corrected" away
  request.customWords = expectedWords
  request.minimumTextHeight = 0
  try VNImageRequestHandler(url: image, orientation: orientation).perform([request])
  return request.results ?? []
}

let arguments = CommandLine.arguments
guard arguments.count == 2 || arguments.count == 4 else {
  print("usage: swift ocr.swift FOLDER [SHARE SHARES]")
  exit(1)
}
let folder = URL(fileURLWithPath: arguments[1])
let share = arguments.count == 4 ? Int(arguments[2])! : 0
let shares = arguments.count == 4 ? Int(arguments[3])! : 1

let images = try FileManager.default
  .contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
  .filter { $0.pathExtension == "jpg" }
  .sorted { $0.path < $1.path }

print("file\tturn\tconfidence\tx\ty\ttext")
for (index, image) in images.enumerated() where index % shares == share {
  // Vision holds on to a lot of memory until the pool is emptied.
  try autoreleasepool {
    for turn in turns {
      for found in try readText(in: image, orientation: turn.orientation) {
        guard let text = found.topCandidates(1).first else { continue }
        let x = found.boundingBox.midX
        let y = 1 - found.boundingBox.midY  // Vision counts up from the bottom
        let fields = [
          image.lastPathComponent, "\(turn.degrees)", "\(text.confidence)", "\(x)", "\(y)",
          text.string,
        ]
        print(fields.joined(separator: "\t"))
      }
    }
  }
}

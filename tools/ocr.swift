// ocr <folder>: reads every .jpg in four directions, prints  file<TAB>turn<TAB>confidence<TAB>x<TAB>y<TAB>text  (box centre as a share of the turned image, from its top left)
import Foundation
import Vision
let dir=CommandLine.arguments[1], files=try! FileManager.default.contentsOfDirectory(atPath:dir).filter{$0.hasSuffix(".jpg")}.sorted()
let turns:[(Int,CGImagePropertyOrientation)]=[(0,.up),(90,.right),(180,.down),(270,.left)], lock=NSLock()
let part=Int(CommandLine.arguments[2])!, of=Int(CommandLine.arguments[3])!
for (i,f) in files.enumerated() where i%of==part { autoreleasepool {
  for (t,o) in turns {
    let r=VNRecognizeTextRequest(); r.recognitionLevel = .accurate; r.usesLanguageCorrection=false; r.recognitionLanguages=["en-US"]; r.minimumTextHeight=0
    r.customWords=["SPIRE","TOWER","STEEPLE","EAVES","CHURCH","CHAPEL","BELFRY","CLOCK","CUPOLA"]
    try? VNImageRequestHandler(url:URL(fileURLWithPath:dir+"/"+f),orientation:o).perform([r])
    for x in r.results ?? [] { if let c=x.topCandidates(1).first { print("\(f)\t\(t)\t\(c.confidence)\t\(x.boundingBox.midX)\t\(1-x.boundingBox.midY)\t\(c.string)") } }
  } } }

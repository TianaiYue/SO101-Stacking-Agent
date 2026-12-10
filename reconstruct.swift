// Photos -> textured mesh with Apple Object Capture (RealityKit PhotogrammetrySession), runs locally on Apple Silicon.
// usage: swift reconstruct.swift <photo_dir> <out_dir> [preview|reduced|medium|full|raw]
// out_dir is a directory: the session writes .usda + .obj + textures there.
import Foundation
import RealityKit

let a = CommandLine.arguments
guard a.count >= 3 else { print("usage: swift reconstruct.swift <photo_dir> <out_dir> [detail]"); exit(2) }
let input = URL(fileURLWithPath: a[1], isDirectory: true)
let output = URL(fileURLWithPath: a[2], isDirectory: true)
try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
let details: [String: PhotogrammetrySession.Request.Detail] =
    ["preview": .preview, "reduced": .reduced, "medium": .medium, "full": .full, "raw": .raw]
let detail = details[a.count > 3 ? a[3] : "medium"] ?? .medium

var config = PhotogrammetrySession.Configuration()
config.sampleOrdering = .unordered
config.featureSensitivity = .normal
config.isObjectMaskingEnabled = true  // drop the table/background from the mesh

let session = try PhotogrammetrySession(input: input, configuration: config)
Task {
    for try await out in session.outputs {
        switch out {
        case .requestProgress(_, let f): print(String(format: "progress %.0f%%", f * 100))
        case .requestComplete(_, let r): print("done:", r)
        case .requestError(_, let e): print("ERROR:", e); exit(1)
        case .invalidSample(let id, let why): print("skip sample \(id): \(why)")
        case .processingComplete: exit(0)
        default: break
        }
    }
}
try session.process(requests: [.modelFile(url: output, detail: detail)])
RunLoop.main.run()

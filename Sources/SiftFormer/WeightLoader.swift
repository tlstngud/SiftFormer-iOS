// ============================================================================
// BaramNuri V2 — Weight Loader
// Loads .bnw binary weight files produced by convert_weights.py
//
// Format: [4-byte header_len] [JSON header \0] [raw tensor data]
// ============================================================================

import Foundation
import Metal

/// Loaded weight tensor info from manifest.
public struct WeightInfo {
    public let shape: [Int]
    public let offset: Int
    public let nbytes: Int
}

/// Model configuration from weight file.
public struct ModelConfig {
    public let version: String
    public let dtype: String
    public let dim: Int
    public let heads: Int
    public let dState: Int
    public let dConv: Int
    public let expand: Int
    public let nFrames: Int
    public let patchSize: Int
    public let imageSize: Int
    public let stage1Tokens: Int
    public let nSlots: Int
    public let stage3bTokens: Int
    public let numClasses: Int
}

/// Loads .bnw weight files and provides tensors.
public final class WeightLoader {
    public let config: ModelConfig
    private let tensorData: Data
    private let manifest: [String: WeightInfo]
    private let engine = MetalEngine.shared

    public init(url: URL) throws {
        let fileData = try Data(contentsOf: url)

        // Read header length (4 bytes, little-endian)
        let headerLen = fileData.withUnsafeBytes { ptr -> Int in
            Int(ptr.load(as: UInt32.self))
        }

        // Parse JSON header
        let headerData = fileData.subdata(in: 4..<(4 + headerLen - 1)) // exclude null terminator
        guard let json = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw WeightLoaderError.invalidHeader
        }

        // Parse config
        self.config = ModelConfig(
            version: json["version"] as? String ?? "unknown",
            dtype: json["dtype"] as? String ?? "float16",
            dim: json["dim"] as? Int ?? 256,
            heads: json["heads"] as? Int ?? 8,
            dState: json["d_state"] as? Int ?? 64,
            dConv: json["d_conv"] as? Int ?? 4,
            expand: json["expand"] as? Int ?? 2,
            nFrames: json["n_frames"] as? Int ?? 30,
            patchSize: json["patch_size"] as? Int ?? 16,
            imageSize: json["image_size"] as? Int ?? 224,
            stage1Tokens: json["stage1_tokens"] as? Int ?? 60,
            nSlots: json["n_slots"] as? Int ?? 6,
            stage3bTokens: json["stage3b_tokens"] as? Int ?? 20,
            numClasses: json["num_classes"] as? Int ?? 4
        )

        // Parse tensor manifest
        var tensors: [String: WeightInfo] = [:]
        if let tensorDict = json["tensors"] as? [String: [String: Any]] {
            for (name, info) in tensorDict {
                let shape = (info["shape"] as? [Int]) ?? []
                let offset = info["offset"] as? Int ?? 0
                let nbytes = info["nbytes"] as? Int ?? 0
                tensors[name] = WeightInfo(shape: shape, offset: offset, nbytes: nbytes)
            }
        }
        self.manifest = tensors

        // Store tensor data
        let dataOffset = 4 + headerLen
        self.tensorData = fileData.subdata(in: dataOffset..<fileData.count)

        print("[WeightLoader] Loaded \(tensors.count) tensors, config: \(config.version)")
    }

    /// Load a named tensor as a GPU Tensor.
    public func tensor(_ name: String) -> Tensor? {
        guard let info = manifest[name] else {
            print("[WeightLoader] Warning: tensor '\(name)' not found")
            return nil
        }

        let buf = tensorData.withUnsafeBytes { (rawPtr: UnsafeRawBufferPointer) -> MTLBuffer in
            let ptr = rawPtr.baseAddress!.advanced(by: info.offset)
            return engine.makeBuffer(ptr, length: info.nbytes)
        }

        return Tensor(buffer: buf, shape: info.shape)
    }

    /// Check if a tensor exists.
    public func has(_ name: String) -> Bool {
        manifest[name] != nil
    }

    /// List all tensor names.
    public var tensorNames: [String] {
        Array(manifest.keys).sorted()
    }
}

public enum WeightLoaderError: Error {
    case invalidHeader
    case tensorNotFound(String)
}

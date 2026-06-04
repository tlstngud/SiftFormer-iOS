// ============================================================================
// BaramNuri V2 — High-Level Inference API
//
// Usage:
//   let model = try BaramNuriInference(weightsURL: url)
//   let result = model.predict(videoFrames: frames)
//   print(result.label, result.confidence)
// ============================================================================

import Metal
import Foundation
import CoreVideo
import Accelerate

/// Classification result.
public struct ClassificationResult {
    public let classIndex: Int
    public let label: String
    public let labelKO: String
    public let confidence: Float
    public let probabilities: [Float]
}

/// Complete BaramNuri V2 inference pipeline.
public final class BaramNuriInference {
    // Class labels
    public static let labels = ["Normal", "Drowsy", "Distracted", "Violence"]
    public static let labelsKO = ["정상", "졸음운전", "주의분산", "폭행"]

    // Model stages
    private let patchEmbed: PatchEmbed
    private let stage1: SpatialMambaFilter
    private let stage2: TransformerStage
    private let stage3a: TemporalMambaCompressor
    private let stage3b: SpatialMambaSelector
    private let stage4: ClassificationStage

    // Config
    private let config: ModelConfig
    private let engine = MetalEngine.shared

    // ImageNet normalization
    private static let mean: [Float] = [0.485, 0.456, 0.406]
    private static let std: [Float] = [0.229, 0.224, 0.225]

    /// Initialize model from .bnw weight file.
    public init(weightsURL: URL) throws {
        let weights = try WeightLoader(url: weightsURL)
        self.config = weights.config

        self.patchEmbed = PatchEmbed(weights: weights)
        self.stage1 = SpatialMambaFilter(
            weights: weights, dim: config.dim, targetTokens: config.stage1Tokens)
        self.stage2 = TransformerStage(
            weights: weights, prefix: "stage2",
            depth: 2, dim: config.dim, heads: config.heads)
        self.stage3a = TemporalMambaCompressor(
            weights: weights, nFrames: config.nFrames,
            nSlots: config.nSlots, dim: config.dim)
        self.stage3b = SpatialMambaSelector(
            weights: weights, targetTokens: config.stage3bTokens, dim: config.dim)
        self.stage4 = ClassificationStage(
            weights: weights, nSlots: config.nSlots, dim: config.dim,
            heads: config.heads, depth: 2, numClasses: config.numClasses)

        print("[BaramNuri] Model loaded: \(config.version)")
    }

    /// Run inference on preprocessed video tensor.
    /// video: [1, 30, 3, 224, 224] as a Float32 tensor (kernels may use FP16 internally).
    /// Uses batch mode: all GPU dispatches share command buffers, sync only at end.
    public func forward(video: Tensor) -> Tensor {
        let B = video.shape[0]
        let T = video.shape[1]
        let D = config.dim

        engine.beginBatch()

        // Stage 0: Patch Embedding
        let videoFlat = video.reshape([B * T, 3, 224, 224])
        let patches = patchEmbed.forward(videoFlat, batchSize: B * T)
            .reshape([B, T, 196, D])

        // Stage 1: Spatial Mamba Filter
        let filtered = stage1.forward(patches: patches, B: B, T: T)
        let K1 = config.stage1Tokens  // 60

        // Stage 2: Batched Transformer
        let enhancedFlat = stage2.forward(filtered.reshape([B * T, K1, D]))
        let enhanced = enhancedFlat.reshape([B, T, K1, D])

        // Stage 3a: Temporal Mamba Compressor
        let slots = stage3a.forward(enhanced, B: B, T: T, N: K1, D: D)
        let S = config.nSlots  // 6

        // Stage 3b: Spatial Mamba Selector
        let compressed = stage3b.forward(slots, B: B, S: S, N: K1, D: D)
        let K2 = config.stage3bTokens  // 20

        // Stage 4: Classification
        let logits = stage4.forward(compressed, B: B, S: S, K: K2, D: D)

        engine.endBatch(wait: true)

        return logits
    }

    /// Predict class from preprocessed video tensor.
    public func predict(video: Tensor) -> ClassificationResult {
        let logits = forward(video: video)
        let logitsFloat = logits.toFloat32Array()

        // Softmax
        let maxVal = logitsFloat.max() ?? 0
        let expVals = logitsFloat.map { exp($0 - maxVal) }
        let expSum = expVals.reduce(0, +)
        let probs = expVals.map { $0 / expSum }

        let classIdx = probs.enumerated().max(by: { $0.element < $1.element })?.offset ?? 0

        return ClassificationResult(
            classIndex: classIdx,
            label: Self.labels[classIdx],
            labelKO: Self.labelsKO[classIdx],
            confidence: probs[classIdx],
            probabilities: probs
        )
    }

    /// Preprocess raw RGB frames for model input.
    /// frames: array of 30 frames, each [3, 224, 224] as Float32 (0-1, ImageNet normalized)
    /// Returns: Tensor [1, 30, 3, 224, 224] as Float32
    public static func preprocessFrames(_ frames: [[Float]]) -> Tensor {
        precondition(frames.count == 30, "Need exactly 30 frames")
        let frameSize = 3 * 224 * 224

        var allData = [Float]()
        allData.reserveCapacity(30 * frameSize)

        for frame in frames {
            precondition(frame.count == frameSize)
            allData.append(contentsOf: frame)
        }

        return Tensor(float32: allData, shape: [1, 30, 3, 224, 224])
    }

    /// Preprocess pixel buffer frames (from camera or video).
    /// Each frame is resized to 224x224 and ImageNet-normalized.
    public static func preprocessPixelBuffers(_ buffers: [CVPixelBuffer]) -> Tensor {
        precondition(buffers.count == 30)
        let size = 224

        var allData = [Float]()
        allData.reserveCapacity(30 * 3 * size * size)

        for buffer in buffers {
            allData.append(contentsOf: pixelBufferToNormalizedCHW(buffer, size: size))
        }

        return Tensor(float32: allData, shape: [1, 30, 3, size, size])
    }

    /// Convert CVPixelBuffer to ImageNet-normalized CHW float array.
    private static func pixelBufferToNormalizedCHW(_ buffer: CVPixelBuffer, size: Int) -> [Float] {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }

        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        guard let baseAddress = CVPixelBufferGetBaseAddress(buffer) else {
            return [Float](repeating: 0, count: 3 * size * size)
        }

        let ptr = baseAddress.assumingMemoryBound(to: UInt8.self)
        var result = [Float](repeating: 0, count: 3 * size * size)

        // Simple nearest-neighbor resize + normalize
        for y in 0..<size {
            let srcY = y * height / size
            for x in 0..<size {
                let srcX = x * width / size
                let pixelOffset = srcY * bytesPerRow + srcX * 4  // BGRA

                let b = Float(ptr[pixelOffset]) / 255.0
                let g = Float(ptr[pixelOffset + 1]) / 255.0
                let r = Float(ptr[pixelOffset + 2]) / 255.0

                // ImageNet normalize, CHW layout
                result[0 * size * size + y * size + x] = (r - mean[0]) / std[0]
                result[1 * size * size + y * size + x] = (g - mean[1]) / std[1]
                result[2 * size * size + y * size + x] = (b - mean[2]) / std[2]
            }
        }

        return result
    }
}

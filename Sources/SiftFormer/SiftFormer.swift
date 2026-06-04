// ============================================================================
// SiftFormer — Driver behavior classification SDK
//
// One-call API. Feed frames (camera buffers, a video file, or raw frames) and
// get a driver-state prediction. Preprocessing (224×224 resize, ImageNet
// normalization, 30-frame uniform sampling) and the model are bundled.
//
//   let classifier = try SiftFormer()
//   let result = try classifier.predict(pixelBuffers: last15SecondsOfFrames)
//   print(result.labelKO, result.confidence)   // e.g. "졸음운전" 0.98
// ============================================================================

import Foundation
import Metal
import CoreVideo
import CoreGraphics
import CoreImage
import AVFoundation

/// Errors thrown by ``SiftFormer``.
public enum SiftFormerError: Error, Sendable {
    /// No Metal-capable GPU is available (e.g. some headless/CI environments).
    case metalUnavailable
    /// The bundled model resource could not be found.
    case modelNotFound
    /// No input frames were provided.
    case noFrames
    /// A frame could not be decoded from the video.
    case frameExtractionFailed
}

/// A driver-behavior prediction.
public struct SiftFormerPrediction: Sendable {
    /// The most likely driver state.
    public let state: SiftFormer.DriverState
    /// Confidence of `state` in `0...1`.
    public let confidence: Float
    /// Probabilities for all classes `[normal, drowsy, distracted, violence]` (sums to 1).
    public let probabilities: [Float]

    /// English label of `state`.
    public var label: String { state.label }
    /// Korean label of `state`.
    public var labelKO: String { state.labelKO }
}

/// Driver behavior video classifier (BaramNuri V2 / SiftFormer 1.5).
///
/// Architecture: 4.9M-param Mamba2 + Transformer hybrid, runs entirely on the
/// Apple GPU via Metal. Validation accuracy ~99.35% on 4 classes.
public final class SiftFormer {

    /// The four driver states the model classifies.
    public enum DriverState: Int, CaseIterable, Sendable {
        case normal = 0
        case drowsy = 1
        case distracted = 2
        case violence = 3

        /// English label.
        public var label: String {
            switch self {
            case .normal: return "Normal"
            case .drowsy: return "Drowsy"
            case .distracted: return "Distracted"
            case .violence: return "Violence"
            }
        }
        /// Korean label.
        public var labelKO: String {
            switch self {
            case .normal: return "정상"
            case .drowsy: return "졸음운전"
            case .distracted: return "주의분산"
            case .violence: return "폭행"
            }
        }
    }

    /// Number of frames the model consumes (input is uniformly sampled to this).
    public static let frameCount = 30
    /// Spatial resolution each frame is processed at.
    public static let inputSize = 224

    private let engine: BaramNuriInference

    /// Loads the bundled model and compiles the Metal kernels.
    ///
    /// Create **once** and reuse — initialization is the expensive part.
    ///
    /// - Important: `SiftFormer` is **not** thread-safe. Serialize calls to
    ///   `predict(...)` (e.g. keep them on a single queue). It uses a shared
    ///   Metal engine; concurrent inference is not supported.
    /// - Throws: ``SiftFormerError/metalUnavailable`` if there is no GPU, or
    ///   ``SiftFormerError/modelNotFound`` if the bundled weights are missing.
    public init() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw SiftFormerError.metalUnavailable
        }
        guard let url = Bundle.module.url(forResource: "siftformer", withExtension: "bnw") else {
            throw SiftFormerError.modelNotFound
        }
        self.engine = try BaramNuriInference(weightsURL: url)
    }

    // MARK: - Prediction

    /// Classify a sequence of camera/video frames.
    ///
    /// Pass however many frames you captured (e.g. ~15 s at 30 fps). They are
    /// uniformly sampled to 30, resized to 224×224, and ImageNet-normalized.
    /// - Parameter pixelBuffers: One or more `CVPixelBuffer`s (any size). Must be
    ///   `kCVPixelFormatType_32BGRA` — the default for `AVCaptureVideoDataOutput`.
    public func predict(pixelBuffers: [CVPixelBuffer]) throws -> SiftFormerPrediction {
        guard !pixelBuffers.isEmpty else { throw SiftFormerError.noFrames }
        let sampled = Self.uniformSample(pixelBuffers, count: Self.frameCount)
        // Bilinear resize (CoreGraphics) to match the training/video preprocessing.
        let frames = sampled.map { Self.normalize(pixelBuffer: $0) }
        let video = BaramNuriInference.preprocessFrames(frames)
        return Self.wrap(engine.predict(video: video))
    }

    /// Classify a video file by extracting 30 uniformly-spaced frames across the clip.
    /// - Parameter url: A local video file URL.
    public func predict(videoURL url: URL) async throws -> SiftFormerPrediction {
        let frames = try await Self.extractNormalizedFrames(from: url, count: Self.frameCount)
        let video = BaramNuriInference.preprocessFrames(frames)
        return Self.wrap(engine.predict(video: video))
    }

    /// Classify pre-normalized frames.
    /// - Parameter frames: Exactly 30 frames, each a flat `[3*224*224]` `Float`
    ///   array in CHW order, already ImageNet-normalized.
    public func predict(normalizedFrames frames: [[Float]]) throws -> SiftFormerPrediction {
        guard frames.count == Self.frameCount else { throw SiftFormerError.noFrames }
        let video = BaramNuriInference.preprocessFrames(frames)
        return Self.wrap(engine.predict(video: video))
    }

    // MARK: - Internals

    private static func wrap(_ r: ClassificationResult) -> SiftFormerPrediction {
        SiftFormerPrediction(
            state: DriverState(rawValue: r.classIndex) ?? .normal,
            confidence: r.confidence,
            probabilities: r.probabilities)
    }

    /// Uniformly pick `count` items. If fewer than `count`, repeat the last.
    static func uniformSample<T>(_ items: [T], count: Int) -> [T] {
        if items.count == count { return items }
        if items.count < count {
            return (0..<count).map { items[min($0, items.count - 1)] }
        }
        let denom = Double(count - 1)
        return (0..<count).map { i in
            items[Int((Double(i) * Double(items.count - 1) / denom).rounded())]
        }
    }

    private static let mean: [Float] = [0.485, 0.456, 0.406]
    private static let std: [Float]  = [0.229, 0.224, 0.225]

    /// Extract `count` uniformly-spaced frames from a video, 224×224, ImageNet-normalized (CHW).
    static func extractNormalizedFrames(from url: URL, count: Int) async throws -> [[Float]] {
        let asset = AVURLAsset(url: url)
        let duration = try await asset.load(.duration)
        let total = duration.seconds.isFinite ? duration.seconds : 0
        let gen = AVAssetImageGenerator(asset: asset)
        gen.appliesPreferredTrackTransform = true
        gen.requestedTimeToleranceBefore = .zero
        gen.requestedTimeToleranceAfter = .zero

        var frames: [[Float]] = []
        frames.reserveCapacity(count)
        for i in 0..<count {
            let secs = count == 1 ? 0 : total * Double(i) / Double(count - 1)
            let time = CMTime(seconds: max(0, min(total, secs)), preferredTimescale: 600)
            let cg: CGImage
            do {
                // Synchronous extraction — available on all supported OS versions.
                cg = try gen.copyCGImage(at: time, actualTime: nil)
            } catch {
                throw SiftFormerError.frameExtractionFailed
            }
            frames.append(normalize(cgImage: cg))
        }
        return frames
    }

    private static let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    /// Render a CVPixelBuffer into 224×224 (bilinear) and produce a normalized CHW array.
    static func normalize(pixelBuffer pb: CVPixelBuffer) -> [Float] {
        let ci = CIImage(cvPixelBuffer: pb)
        guard let cg = ciContext.createCGImage(ci, from: ci.extent) else {
            return [Float](repeating: 0, count: 3 * inputSize * inputSize)
        }
        return normalize(cgImage: cg)
    }

    /// Render a CGImage into 224×224 RGBA and produce a normalized CHW float array.
    static func normalize(cgImage: CGImage) -> [Float] {
        let size = inputSize
        var rgba = [UInt8](repeating: 0, count: size * size * 4)
        let space = CGColorSpaceCreateDeviceRGB()
        rgba.withUnsafeMutableBytes { raw in
            guard let ctx = CGContext(
                data: raw.baseAddress, width: size, height: size,
                bitsPerComponent: 8, bytesPerRow: size * 4, space: space,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return }
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: size, height: size))
        }
        let plane = size * size
        var out = [Float](repeating: 0, count: 3 * plane)
        for y in 0..<size {
            for x in 0..<size {
                let p = (y * size + x) * 4
                let r = Float(rgba[p])     / 255.0
                let g = Float(rgba[p + 1]) / 255.0
                let b = Float(rgba[p + 2]) / 255.0
                out[0 * plane + y * size + x] = (r - mean[0]) / std[0]
                out[1 * plane + y * size + x] = (g - mean[1]) / std[1]
                out[2 * plane + y * size + x] = (b - mean[2]) / std[2]
            }
        }
        return out
    }
}

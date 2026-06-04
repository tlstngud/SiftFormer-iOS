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

    /// Resize a CVPixelBuffer to 224×224 (cv2 `INTER_LINEAR`) → ImageNet-normalized CHW.
    static func normalize(pixelBuffer pb: CVPixelBuffer) -> [Float] {
        if CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_32BGRA {
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
            if let base = CVPixelBufferGetBaseAddress(pb) {
                let ptr = base.assumingMemoryBound(to: UInt8.self)
                return cv2Normalize(ptr,
                    srcW: CVPixelBufferGetWidth(pb), srcH: CVPixelBufferGetHeight(pb),
                    bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
                    rOff: 2, gOff: 1, bOff: 0, stride: 4)        // BGRA
            }
        }
        // Any other format (e.g. YUV) → rasterize to a CGImage, then cv2.
        let ci = CIImage(cvPixelBuffer: pb)
        guard let cg = ciContext.createCGImage(ci, from: ci.extent) else {
            return [Float](repeating: 0, count: 3 * inputSize * inputSize)
        }
        return normalize(cgImage: cg)
    }

    /// Resize a CGImage to 224×224 (cv2 `INTER_LINEAR`) → ImageNet-normalized CHW.
    /// The image is rasterized 1:1 (no CG resampling) and resized by ``cv2Normalize``.
    static func normalize(cgImage cg: CGImage) -> [Float] {
        let w = cg.width, h = cg.height
        guard w > 0, h > 0 else { return [Float](repeating: 0, count: 3 * inputSize * inputSize) }
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let space = CGColorSpaceCreateDeviceRGB()
        rgba.withUnsafeMutableBytes { raw in
            if let ctx = CGContext(data: raw.baseAddress, width: w, height: h,
                                   bitsPerComponent: 8, bytesPerRow: w * 4, space: space,
                                   bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) {
                ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))   // 1:1, no resampling
            }
        }
        return rgba.withUnsafeBufferPointer { buf in
            cv2Normalize(buf.baseAddress!, srcW: w, srcH: h, bytesPerRow: w * 4,
                         rOff: 0, gOff: 1, bOff: 2, stride: 4)              // RGBA
        }
    }

    /// OpenCV `cv2.resize(..., INTER_LINEAR)` reproduced exactly: `(d+0.5)·scale − 0.5`
    /// source mapping, plain bilinear (no anti-aliasing), BORDER_REPLICATE — the resize
    /// the model was trained with. Output is 224×224, ImageNet-normalized, CHW.
    static func cv2Normalize(_ ptr: UnsafePointer<UInt8>, srcW: Int, srcH: Int,
                             bytesPerRow: Int, rOff: Int, gOff: Int, bOff: Int, stride: Int) -> [Float] {
        let dst = inputSize, plane = dst * dst
        var out = [Float](repeating: 0, count: 3 * plane)
        guard srcW > 0, srcH > 0 else { return out }
        let scaleX = Float(srcW) / Float(dst), scaleY = Float(srcH) / Float(dst)

        // Per-column source indices + weights (computed once).
        var xs0 = [Int](repeating: 0, count: dst), xs1 = [Int](repeating: 0, count: dst)
        var wxs = [Float](repeating: 0, count: dst)
        for d in 0..<dst {
            var f = (Float(d) + 0.5) * scaleX - 0.5
            var s = Int(f.rounded(.down)); f -= Float(s)
            if s < 0 { s = 0; f = 0 }
            if s >= srcW - 1 { s = srcW - 1; f = 0 }
            xs0[d] = s * stride; xs1[d] = min(s + 1, srcW - 1) * stride; wxs[d] = f
        }
        let mR = mean[0], mG = mean[1], mB = mean[2], sR = std[0], sG = std[1], sB = std[2]

        for dy in 0..<dst {
            var fy = (Float(dy) + 0.5) * scaleY - 0.5
            var y0 = Int(fy.rounded(.down)); fy -= Float(y0)
            if y0 < 0 { y0 = 0; fy = 0 }
            if y0 >= srcH - 1 { y0 = srcH - 1; fy = 0 }
            let y1 = min(y0 + 1, srcH - 1)
            let row0 = y0 * bytesPerRow, row1 = y1 * bytesPerRow
            let wy = fy
            for dx in 0..<dst {
                let x0 = xs0[dx], x1 = xs1[dx], wx = wxs[dx]
                let w00 = (1 - wx) * (1 - wy), w10 = wx * (1 - wy)
                let w01 = (1 - wx) * wy,       w11 = wx * wy
                let b00 = row0 + x0, b10 = row0 + x1, b01 = row1 + x0, b11 = row1 + x1
                let idx = dy * dst + dx
                let r = (Float(ptr[b00 + rOff]) * w00 + Float(ptr[b10 + rOff]) * w10
                       + Float(ptr[b01 + rOff]) * w01 + Float(ptr[b11 + rOff]) * w11) / 255.0
                let g = (Float(ptr[b00 + gOff]) * w00 + Float(ptr[b10 + gOff]) * w10
                       + Float(ptr[b01 + gOff]) * w01 + Float(ptr[b11 + gOff]) * w11) / 255.0
                let b = (Float(ptr[b00 + bOff]) * w00 + Float(ptr[b10 + bOff]) * w10
                       + Float(ptr[b01 + bOff]) * w01 + Float(ptr[b11 + bOff]) * w11) / 255.0
                out[idx]             = (r - mR) / sR
                out[plane + idx]     = (g - mG) / sG
                out[2 * plane + idx] = (b - mB) / sB
            }
        }
        return out
    }
}

// ============================================================================
// BaramNuri V2 — GPU Tensor
// Lightweight wrapper around MTLBuffer with shape tracking.
// All data stored as Float32 for maximum precision.
// ============================================================================

import Metal
import Foundation

/// GPU tensor backed by MTLBuffer.
/// All operations are Float32 for maximum precision.
public final class Tensor {
    public let buffer: MTLBuffer
    public let byteOffset: Int   // offset into buffer for zero-copy slicing
    public let shape: [Int]
    public let count: Int  // total elements
    private let _owner: Tensor?  // keep parent alive for views (slice/reshape)

    /// Bytes per element (4 for Float32)
    public static let elementSize = 4

    public var byteCount: Int { count * Self.elementSize }

    // MARK: - Init

    /// Create tensor with pre-existing buffer (weight tensors, slices).
    public init(buffer: MTLBuffer, shape: [Int], byteOffset: Int = 0) {
        self.buffer = buffer
        self.byteOffset = byteOffset
        self.shape = shape
        self.count = shape.reduce(1, *)
        self._owner = nil
    }

    /// Internal init for views that keeps parent alive.
    private init(buffer: MTLBuffer, shape: [Int], byteOffset: Int, owner: Tensor) {
        self.buffer = buffer
        self.byteOffset = byteOffset
        self.shape = shape
        self.count = shape.reduce(1, *)
        self._owner = owner
    }

    /// Create empty tensor with given shape.
    public init(shape: [Int]) {
        self.shape = shape
        self.count = shape.reduce(1, *)
        self.byteOffset = 0
        self.buffer = MetalEngine.shared.makeBuffer(length: count * Self.elementSize)
        self._owner = nil
    }

    /// Create tensor from raw data pointer.
    public init(data: UnsafeRawPointer, shape: [Int]) {
        self.shape = shape
        self.count = shape.reduce(1, *)
        self.byteOffset = 0
        self.buffer = MetalEngine.shared.makeBuffer(data, length: count * Self.elementSize)
        self._owner = nil
    }

    /// Create tensor from Float32 array (stored directly as Float32).
    public init(float32 data: [Float], shape: [Int]) {
        self.shape = shape
        let totalCount = shape.reduce(1, *)
        self.count = totalCount
        self.byteOffset = 0
        self.buffer = data.withUnsafeBufferPointer { ptr in
            MetalEngine.shared.makeBuffer(ptr.baseAddress!, length: totalCount * Self.elementSize)
        }
        self._owner = nil
    }

    /// Create zero-filled tensor.
    public static func zeros(_ shape: [Int]) -> Tensor {
        let t = Tensor(shape: shape)
        memset(t.buffer.contents(), 0, t.byteCount)
        return t
    }

    // MARK: - Shape Utilities

    /// Number of dimensions.
    public var ndim: Int { shape.count }

    /// Reshape (view only, no copy). Preserves byteOffset. Keeps parent alive.
    public func reshape(_ newShape: [Int]) -> Tensor {
        var resolved = newShape
        let inferIdx = resolved.firstIndex(of: -1)
        if let idx = inferIdx {
            let known = resolved.filter { $0 != -1 }.reduce(1, *)
            resolved[idx] = count / known
        }
        precondition(resolved.reduce(1, *) == count,
                     "Cannot reshape \(shape) to \(resolved)")
        return Tensor(buffer: buffer, shape: resolved, byteOffset: byteOffset, owner: self)
    }

    /// Zero-copy slice: returns a view into the same buffer at an offset.
    /// offset is in elements (not bytes). Keeps parent alive.
    public func slice(offset: Int, shape: [Int]) -> Tensor {
        let newByteOffset = self.byteOffset + offset * Self.elementSize
        return Tensor(buffer: buffer, shape: shape, byteOffset: newByteOffset, owner: self)
    }

    // MARK: - Data Access

    /// Read data as Float32 array.
    public func toFloat32Array() -> [Float] {
        let ptr = buffer.contents().advanced(by: byteOffset)
            .bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: ptr, count: count))
    }

    /// Read data as Float16 array (downconvert from Float32).
    public func toFloat16Array() -> [Float16] {
        return toFloat32Array().map { Float16($0) }
    }

    // MARK: - Params Buffer Creation

    /// Create a params buffer from a struct.
    public static func paramsBuffer<T>(_ value: T) -> MTLBuffer {
        var v = value
        return withUnsafeBytes(of: &v) { ptr in
            MetalEngine.shared.makeBuffer(ptr.baseAddress!, length: MemoryLayout<T>.size)
        }
    }
}

// MARK: - Params Structs (must match Metal shader structs)

public struct ScanParams {
    var batch_size: Int32
    var seq_len: Int32
}

public struct ScanFusedParams {
    var batch_size: Int32
    var seq_len: Int32
    var nheads: Int32
}

public struct Conv1dParams {
    var batch_size: Int32
    var seq_len: Int32
    var channels: Int32
    var kernel_size: Int32
}

public struct NormGateParams {
    var batch_size: Int32
    var seq_len: Int32
    var dim: Int32
    var eps: Float
}

public struct LayerNormParams {
    var count: Int32
    var dim: Int32
    var eps: Float
}

public struct MatMulParams {
    var M: Int32
    var N: Int32
    var K: Int32
    var alpha: Float
}

public struct AttentionParams {
    var batch: Int32
    var N: Int32
    var head_dim: Int32
    var scale: Float
}

public struct ElementWiseParams {
    var count: Int32
}

public struct SoftmaxParams {
    var num_rows: Int32
    var row_len: Int32
}

public struct MeanPoolParams {
    var B: Int32
    var N: Int32
    var D: Int32
}

public struct PatchEmbedParams {
    var B: Int32
    var H: Int32
    var W: Int32
    var C: Int32
    var patch_size: Int32
    var grid_h: Int32
    var grid_w: Int32
    var dim: Int32
}

public struct TopKParams {
    var B: Int32
    var N: Int32
    var K: Int32
}

public struct GatherParams {
    var B: Int32
    var N: Int32
    var K: Int32
    var D: Int32
}

public struct DualGatherParams {
    var BT: Int32
    var N: Int32
    var K: Int32
    var D: Int32
}

public struct SoftplusParams {
    var count: Int32
    var nheads: Int32
}

public struct ConcatDeltaParams {
    var B: Int32
    var N: Int32
    var D: Int32
}

public struct PosEmbedParams {
    var B: Int32
    var N: Int32
    var D: Int32
}

public struct TemporalPEParams {
    var B: Int32
    var S: Int32
    var K: Int32
    var D: Int32
}

public struct WeightedSumParams {
    var BN: Int32
    var S: Int32
    var F: Int32
    var D: Int32
}

// GPU data layout param structs

public struct QKVSplitParams {
    var B: Int32
    var N: Int32
    var heads: Int32
    var headDim: Int32
}

public struct PermuteParams {
    var B: Int32
    var T: Int32
    var N: Int32
    var D: Int32
}

public struct AppendCoordsParams {
    var B: Int32
    var N: Int32
    var D: Int32
    var gridSize: Int32
}

public struct SplitParams {
    var BL: Int32
    var D_total: Int32
    var D1: Int32
    var D2: Int32
    var D3: Int32
}

public struct Im2ColParams {
    var B: Int32
    var C: Int32
    var H: Int32
    var W: Int32
    var kH: Int32
    var kW: Int32
    var strideH: Int32
    var strideW: Int32
    var gridH: Int32
    var gridW: Int32
}

public struct FusedGateParams {
    var B: Int32
    var N: Int32
    var D: Int32
    var gridSize: Int32
}

public struct FusedLinear1Params {
    var rows: Int32
    var D: Int32
}

public struct TopKGatherParams {
    var B: Int32
    var N: Int32
    var K: Int32
    var D: Int32
}

public struct FusedPermuteNormParams {
    var B: Int32
    var T: Int32
    var N: Int32
    var D: Int32
    var eps: Float
}

public struct FusedWeightedSumPermuteParams {
    var B: Int32
    var N: Int32
    var S: Int32
    var F: Int32
    var D: Int32
}

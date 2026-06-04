// ============================================================================
// SiftFormer — Neural Network Layers
// Reusable layer implementations (Linear, LayerNorm, activations) on Metal.
// ============================================================================

import Metal
import MetalPerformanceShaders
import Foundation

/// Metal-accelerated Linear layer (matmul + optional bias).
public final class Linear {
    /// Toggle MPS (MPSMatrixMultiplication) vs custom Metal kernels.
    /// MPS path uses MPSMatrixMultiplication for the matmul and a separate
    /// compute pass for bias addition (add_bias_broadcast_f16).
    public static var useMPS: Bool = true

    let weight: Tensor   // [outDim, inDim] stored as row-major
    let bias: Tensor?    // [outDim] or nil
    let inDim: Int
    let outDim: Int
    private let engine = MetalEngine.shared

    public init(weight: Tensor, bias: Tensor? = nil) {
        self.weight = weight
        self.bias = bias
        self.outDim = weight.shape[0]
        self.inDim = weight.shape[1]
    }

    /// Forward: input [*, inDim] → output [*, outDim]
    public func forward(_ input: Tensor) -> Tensor {
        if Self.useMPS,
           let cmdBuf = engine.pauseBatchForMPS() {
            return forwardMPS(input, commandBuffer: cmdBuf)
        } else {
            return forwardMetal(input)
        }
    }

    // MARK: - MPS Path (MPSMatrixMultiplication)

    /// MPS-accelerated forward using MPSMatrixMultiplication.
    /// Encodes matmul on the given command buffer, then optionally adds bias
    /// via a custom compute kernel (add_bias_broadcast_f16).
    private func forwardMPS(_ input: Tensor, commandBuffer: MTLCommandBuffer) -> Tensor {
        let totalRows = input.count / inDim
        let output = Tensor(shape: Array(input.shape.dropLast()) + [outDim])

        // FP32 data type for MPS
        let dataType = MPSDataType.float32

        // Create matrix descriptors
        //   input:  [totalRows, inDim]
        //   weight: [outDim, inDim] — MPS transposes right matrix
        //   output: [totalRows, outDim]
        let inputDesc  = MPSMatrixDescriptor(rows: totalRows, columns: inDim,
                                             rowBytes: inDim * 4, dataType: dataType)
        let weightDesc = MPSMatrixDescriptor(rows: outDim, columns: inDim,
                                             rowBytes: inDim * 4, dataType: dataType)
        let outputDesc = MPSMatrixDescriptor(rows: totalRows, columns: outDim,
                                             rowBytes: outDim * 4, dataType: dataType)

        // Wrap Metal buffers as MPS matrices
        let inputMatrix  = MPSMatrix(buffer: input.buffer, offset: input.byteOffset,
                                     descriptor: inputDesc)
        let weightMatrix = MPSMatrix(buffer: weight.buffer, offset: 0,
                                     descriptor: weightDesc)
        let outputMatrix = MPSMatrix(buffer: output.buffer, offset: 0,
                                     descriptor: outputDesc)

        // Create MPSMatrixMultiplication:
        //   C = alpha * A * B^T + beta * C
        //   transposeLeft = false, transposeRight = true
        //   alpha = 1.0, beta = 0.0
        let matmul = MPSMatrixMultiplication(
            device: engine.device,
            transposeLeft: false,
            transposeRight: true,
            resultRows: totalRows,
            resultColumns: outDim,
            interiorColumns: inDim,
            alpha: 1.0,
            beta: 0.0
        )

        // Encode the MPS matmul onto the batch command buffer
        matmul.encode(commandBuffer: commandBuffer,
                      leftMatrix: inputMatrix,
                      rightMatrix: weightMatrix,
                      resultMatrix: outputMatrix)

        // If bias exists, add it via a separate compute pass
        if let bias = bias {
            // Get a compute command encoder from the command buffer
            guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
                fatalError("[Linear.forwardMPS] Failed to create compute encoder for bias")
            }

            let pso = engine.pipeline("add_bias_broadcast_f16")
            encoder.setComputePipelineState(pso)

            // buffer(0): output (in-place)
            encoder.setBuffer(output.buffer, offset: 0, index: 0)
            // buffer(1): bias
            encoder.setBuffer(bias.buffer, offset: bias.byteOffset, index: 1)

            // buffer(2): count = totalRows * outDim
            var count = Int32(totalRows * outDim)
            encoder.setBytes(&count, length: MemoryLayout<Int32>.size, index: 2)
            // buffer(3): cols = outDim
            var cols = Int32(outDim)
            encoder.setBytes(&cols, length: MemoryLayout<Int32>.size, index: 3)

            let total = totalRows * outDim
            let tgWidth = min(1024, total)
            encoder.dispatchThreads(
                MTLSize(width: total, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1)
            )
            encoder.endEncoding()
        }

        return output
    }

    // MARK: - Metal Path (Custom Kernels)

    /// Custom Metal kernel forward using matmul_f16 / matmul_bias_f16.
    private func forwardMetal(_ input: Tensor) -> Tensor {
        let totalRows = input.count / inDim
        let M = Int32(totalRows)
        let N = Int32(outDim)
        let K = Int32(inDim)

        let output = Tensor(shape: Array(input.shape.dropLast()) + [outDim])
        let tgSize = MTLSize(width: 32, height: 32, depth: 1)

        if let bias = bias {
            engine.dispatch(
                "matmul_bias_f16",
                buffers: [input.buffer, weight.buffer, output.buffer, bias.buffer],
                offsets: [input.byteOffset, 0, 0, 0],
                params: MatMulParams(M: M, N: N, K: K, alpha: 1.0),
                paramsIndex: 4,
                threads: MTLSize(width: Int(N), height: Int(M), depth: 1),
                threadgroupSize: tgSize
            )
        } else {
            engine.dispatch(
                "matmul_f16",
                buffers: [input.buffer, weight.buffer, output.buffer],
                offsets: [input.byteOffset, 0, 0],
                params: MatMulParams(M: M, N: N, K: K, alpha: 1.0),
                paramsIndex: 3,
                threads: MTLSize(width: Int(N), height: Int(M), depth: 1),
                threadgroupSize: tgSize
            )
        }

        return output
    }
}

/// Metal-accelerated LayerNorm.
public final class LayerNorm {
    let weight: Tensor   // [dim]
    let bias: Tensor     // [dim]
    let dim: Int
    let eps: Float
    private let engine = MetalEngine.shared

    public init(weight: Tensor, bias: Tensor, eps: Float = 1e-5) {
        self.weight = weight
        self.bias = bias
        self.dim = weight.shape[0]
        self.eps = eps
    }

    /// Forward: input [..., dim] → output [..., dim]
    public func forward(_ input: Tensor) -> Tensor {
        let count = input.count / dim
        let output = Tensor(shape: input.shape)

        engine.dispatch(
            "layernorm_tg_f16",
            buffers: [input.buffer, weight.buffer, bias.buffer, output.buffer],
            offsets: [input.byteOffset, 0, 0, 0],
            params: LayerNormParams(
                count: Int32(count), dim: Int32(dim), eps: eps),
            paramsIndex: 4,
            threads: MTLSize(width: count * 256, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: 256, height: 1, depth: 1)
        )

        return output
    }
}

/// Metal-accelerated RMSNorm (used inside Mamba blocks).
public final class RMSNorm {
    let weight: Tensor  // [dim]
    let dim: Int
    let eps: Float

    public init(weight: Tensor, eps: Float = 1e-5) {
        self.weight = weight
        self.dim = weight.shape[0]
        self.eps = eps
    }
}

// MARK: - Activation Functions

public enum Activations {
    private static let engine = MetalEngine.shared

    /// GELU activation.
    public static func gelu(_ input: Tensor) -> Tensor {
        let output = Tensor(shape: input.shape)
        engine.dispatch(
            "gelu_f16",
            buffers: [input.buffer, output.buffer],
            offsets: [input.byteOffset, 0],
            params: ElementWiseParams(count: Int32(input.count)),
            paramsIndex: 2,
            threads: MTLSize(width: input.count, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: min(1024, input.count), height: 1, depth: 1)
        )
        return output
    }

    /// SiLU activation.
    public static func silu(_ input: Tensor) -> Tensor {
        let output = Tensor(shape: input.shape)
        engine.dispatch(
            "silu_f16",
            buffers: [input.buffer, output.buffer],
            offsets: [input.byteOffset, 0],
            params: ElementWiseParams(count: Int32(input.count)),
            paramsIndex: 2,
            threads: MTLSize(width: input.count, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: min(1024, input.count), height: 1, depth: 1)
        )
        return output
    }

    /// Sigmoid activation.
    public static func sigmoid(_ input: Tensor) -> Tensor {
        let output = Tensor(shape: input.shape)
        engine.dispatch(
            "sigmoid_f16",
            buffers: [input.buffer, output.buffer],
            offsets: [input.byteOffset, 0],
            params: ElementWiseParams(count: Int32(input.count)),
            paramsIndex: 2,
            threads: MTLSize(width: input.count, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: min(1024, input.count), height: 1, depth: 1)
        )
        return output
    }

    /// Row-wise softmax.
    public static func softmax(_ input: Tensor, rowLen: Int) -> Tensor {
        let numRows = input.count / rowLen
        let output = Tensor(shape: input.shape)
        engine.dispatch(
            "softmax_f16",
            buffers: [input.buffer, output.buffer],
            offsets: [input.byteOffset, 0],
            params: SoftmaxParams(
                num_rows: Int32(numRows), row_len: Int32(rowLen)),
            paramsIndex: 2,
            threads: MTLSize(width: numRows, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: min(1024, numRows), height: 1, depth: 1)
        )
        return output
    }
}

// MARK: - Element-wise Operations

public enum ElementOps {
    private static let engine = MetalEngine.shared

    /// a + b (element-wise)
    public static func add(_ a: Tensor, _ b: Tensor) -> Tensor {
        precondition(a.count == b.count)
        let output = Tensor(shape: a.shape)
        engine.dispatch(
            "element_add_f16",
            buffers: [a.buffer, b.buffer, output.buffer],
            offsets: [a.byteOffset, b.byteOffset, 0],
            params: ElementWiseParams(count: Int32(a.count)),
            paramsIndex: 3,
            threads: MTLSize(width: a.count, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: min(1024, a.count), height: 1, depth: 1)
        )
        return output
    }

    /// a += b (in-place)
    public static func addInplace(_ a: Tensor, _ b: Tensor) {
        precondition(a.count == b.count)
        engine.dispatch(
            "element_add_inplace_f16",
            buffers: [a.buffer, b.buffer],
            offsets: [a.byteOffset, b.byteOffset],
            params: ElementWiseParams(count: Int32(a.count)),
            paramsIndex: 2,
            threads: MTLSize(width: a.count, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: min(1024, a.count), height: 1, depth: 1)
        )
    }

    /// a * b (element-wise)
    public static func mul(_ a: Tensor, _ b: Tensor) -> Tensor {
        precondition(a.count == b.count)
        let output = Tensor(shape: a.shape)
        engine.dispatch(
            "element_mul_f16",
            buffers: [a.buffer, b.buffer, output.buffer],
            offsets: [a.byteOffset, b.byteOffset, 0],
            params: ElementWiseParams(count: Int32(a.count)),
            paramsIndex: 3,
            threads: MTLSize(width: a.count, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: min(1024, a.count), height: 1, depth: 1)
        )
        return output
    }

    /// Mean pooling: [B, N, D] → [B, D]
    public static func meanPool(_ input: Tensor, B: Int, N: Int, D: Int) -> Tensor {
        let output = Tensor(shape: [B, D])
        engine.dispatch(
            "mean_pool_f16",
            buffers: [input.buffer, output.buffer],
            offsets: [input.byteOffset, 0],
            params: MeanPoolParams(
                B: Int32(B), N: Int32(N), D: Int32(D)),
            paramsIndex: 2,
            threads: MTLSize(width: B, height: D, depth: 1),
            threadgroupSize: MTLSize(width: 1, height: min(D, 256), depth: 1)
        )
        return output
    }
}

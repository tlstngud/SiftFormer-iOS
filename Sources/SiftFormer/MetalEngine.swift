// ============================================================================
// SiftFormer — Metal Engine
// Metal device, pipeline, and kernel dispatch management.
//
// - Encoder reuse: single encoder per batch (not per dispatch)
// - setBytes: params passed inline (no MTLBuffer allocation)
// - Runtime source compilation of the bundled shader library
//
// NOTE: not thread-safe. Serialize all inference calls (see SiftFormer docs).
// ============================================================================

import Metal
import MetalPerformanceShaders
import Foundation

/// Central Metal engine managing device, command queue, and compute pipelines.
public final class MetalEngine {
    public static let shared = MetalEngine()

    public let device: MTLDevice
    public let queue: MTLCommandQueue
    private let library: MTLLibrary
    private var pipelines: [String: MTLComputePipelineState] = [:]

    // Batch mode: accumulate dispatches in one command buffer + single encoder
    private var batchCmdBuf: MTLCommandBuffer?
    private var batchEncoder: MTLComputeCommandEncoder?

    private init() {
        guard let device = MTLCreateSystemDefaultDevice() else {
            fatalError("[MetalEngine] No Metal device available")
        }
        self.device = device
        guard let queue = device.makeCommandQueue() else {
            fatalError("[MetalEngine] Failed to create command queue")
        }
        self.queue = queue

        // Load Metal library — prefer runtime source compilation (matches /tmp binary)
        guard let library = Self.loadLibrary(device: device) else {
            fatalError("[MetalEngine] Failed to load Metal shader library")
        }
        self.library = library

        // Pre-compile all kernel pipelines
        self.compilePipelines()
    }

    /// Load Metal shader library. Priority:
    /// 1. Runtime source compilation from the bundled shader source (SPM resource)
    /// 2. Pre-compiled default library (fallback)
    private static func loadLibrary(device: MTLDevice) -> MTLLibrary? {
        // Runtime source compilation from the bundled shader source (SPM resource).
        if let url = Bundle.module.url(forResource: "siftformer_kernels", withExtension: "txt"),
           let source = try? String(contentsOf: url, encoding: .utf8) {
            do {
                // Disable fast-math. Xcode 26's Metal compiler defaults to aggressive
                // fast-math which distorts FP16 results (classes flushed to 0, mis-
                // classification on-device; NaN on macOS). Safe math restores accuracy.
                let opts = MTLCompileOptions()
                if #available(iOS 18.0, macOS 15.0, *) {
                    opts.mathMode = .safe
                } else {
                    opts.fastMathEnabled = false
                }
                let lib = try device.makeLibrary(source: source, options: opts)
                print("[MetalEngine] Loaded library from runtime source compilation (math=safe)")
                return lib
            } catch {
                print("[MetalEngine] Runtime compilation failed: \(error)")
            }
        }

        // Fallback: Xcode pre-compiled default library
        if let lib = device.makeDefaultLibrary() {
            print("[MetalEngine] Loaded library from Xcode default metallib")
            return lib
        }

        return nil
    }

    private func compilePipelines() {
        let kernelNames = [
            // Mamba kernels
            "selective_scan_f16", "selective_scan_f16_fused", "selective_scan_f16_shared",
            "depthwise_conv1d_silu_f16", "depthwise_conv1d_silu_x4_f16",
            "rmsnorm_silu_gate_tg_f16",
            "softplus_with_bias_f16",
            // Norm
            "layernorm_tg_f16",
            // MatMul
            "matmul_f16", "matmul_bias_f16",
            // Attention
            "attention_fused_f16", "attention_kv_shared_f16",
            // Activations
            "gelu_f16", "silu_f16", "sigmoid_f16",
            // Element-wise
            "element_add_f16", "element_add_inplace_f16", "element_mul_f16",
            // Utility
            "softmax_f16", "mean_pool_f16",
            "patch_embed_f16",
            "topk_f16", "gather_weight_f16", "topk_gather_f16",
            "dual_gather_weight_f16",
            "concat_delta_f16",
            "add_pos_embed_f16", "add_temporal_pe_f16",
            "sigmoid_threshold_f16",
            "weighted_sum_f16", "fused_permute_layernorm_f16", "fused_weighted_sum_permute_f16",
            // GPU data layout kernels
            "qkv_split_f16", "attn_reorder_f16",
            "permute_btnd_bntd_f16", "permute_bnsd_bsnd_f16",
            "append_coords_f16",
            "split_3way_f16",
            "im2col_stride_f16",
            "add_bias_broadcast_f16",
            // Fused gate kernels
            "fused_gate_coords_sigmoid_f16",
            "fused_linear1_sigmoid_f16",
        ]

        for name in kernelNames {
            guard let fn = library.makeFunction(name: name) else {
                print("[MetalEngine] Warning: function '\(name)' not found")
                continue
            }
            do {
                pipelines[name] = try device.makeComputePipelineState(function: fn)
            } catch {
                print("[MetalEngine] Warning: failed to compile '\(name)': \(error)")
            }
        }

        print("[MetalEngine] Compiled \(pipelines.count) pipelines")
    }

    // MARK: - Pipeline Access

    public func pipeline(_ name: String) -> MTLComputePipelineState {
        guard let p = pipelines[name] else {
            fatalError("[MetalEngine] Pipeline '\(name)' not found")
        }
        return p
    }

    // MARK: - Buffer Creation

    /// Create a Metal buffer from raw bytes (always shared — CPU provides data).
    public func makeBuffer(_ data: UnsafeRawPointer, length: Int) -> MTLBuffer {
        guard let buf = device.makeBuffer(bytes: data, length: length, options: .storageModeShared) else {
            fatalError("[MetalEngine] Failed to create buffer of \(length) bytes")
        }
        return buf
    }

    /// Create an empty Metal buffer.
    public func makeBuffer(length: Int) -> MTLBuffer {
        guard let buf = device.makeBuffer(length: length, options: .storageModeShared) else {
            fatalError("[MetalEngine] Failed to create buffer of \(length) bytes")
        }
        return buf
    }

    // MARK: - Batch Mode

    /// Begin batching: all subsequent dispatches share one command buffer + encoder.
    public func beginBatch() {
        precondition(batchCmdBuf == nil, "Already in batch mode")
        batchCmdBuf = queue.makeCommandBuffer()
    }

    /// Flush current batch (commit + wait), then start a new batch.
    public func syncBatch() {
        guard let buf = batchCmdBuf else { return }
        batchEncoder?.endEncoding()
        batchEncoder = nil
        buf.commit()
        buf.waitUntilCompleted()
        batchCmdBuf = queue.makeCommandBuffer()
    }

    /// Pause batch encoder for external encoding (MPS operations).
    /// Returns the current batch command buffer. Next dispatch() auto-creates new encoder.
    public func pauseBatchForMPS() -> MTLCommandBuffer? {
        batchEncoder?.endEncoding()
        batchEncoder = nil
        return batchCmdBuf
    }

    /// End batch mode, commit and optionally wait.
    public func endBatch(wait: Bool = true) {
        guard let buf = batchCmdBuf else { return }
        batchEncoder?.endEncoding()
        batchEncoder = nil
        buf.commit()
        if wait { buf.waitUntilCompleted() }
        batchCmdBuf = nil
    }

    // MARK: - Dispatch (Optimized: encoder reuse + setBytes)

    /// Get or create encoder for current batch. Reuses across dispatches.
    private func getEncoder(for cmdBuf: MTLCommandBuffer, isBatched: Bool) -> MTLComputeCommandEncoder {
        if isBatched, let existing = batchEncoder {
            return existing
        }
        guard let encoder = cmdBuf.makeComputeCommandEncoder() else {
            fatalError("[MetalEngine] Failed to create command encoder")
        }
        if isBatched {
            batchEncoder = encoder
        }
        return encoder
    }

    /// Encode and dispatch a compute kernel (legacy: params as MTLBuffer in buffers array).
    @discardableResult
    public func dispatch(
        _ kernelName: String,
        buffers: [MTLBuffer],
        offsets: [Int] = [],
        threads: MTLSize,
        threadgroupSize: MTLSize,
        waitUntilCompleted: Bool = false
    ) -> MTLCommandBuffer {
        let pso = pipeline(kernelName)

        let cmdBuf: MTLCommandBuffer
        let isBatched: Bool
        if let batch = batchCmdBuf {
            cmdBuf = batch
            isBatched = true
        } else {
            guard let newBuf = queue.makeCommandBuffer() else {
                fatalError("[MetalEngine] Failed to create command buffer")
            }
            cmdBuf = newBuf
            isBatched = false
        }

        let encoder = getEncoder(for: cmdBuf, isBatched: isBatched)

        encoder.setComputePipelineState(pso)
        for (i, buf) in buffers.enumerated() {
            let offset = i < offsets.count ? offsets[i] : 0
            encoder.setBuffer(buf, offset: offset, index: i)
        }
        encoder.dispatchThreads(threads, threadsPerThreadgroup: threadgroupSize)

        if !isBatched {
            encoder.endEncoding()
            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()
        }

        return cmdBuf
    }

    /// Dispatch with inline params via setBytes (no buffer allocation for params struct).
    @discardableResult
    public func dispatch<P>(
        _ kernelName: String,
        buffers: [MTLBuffer],
        offsets: [Int] = [],
        params: P,
        paramsIndex: Int,
        threads: MTLSize,
        threadgroupSize: MTLSize
    ) -> MTLCommandBuffer {
        let pso = pipeline(kernelName)

        let cmdBuf: MTLCommandBuffer
        let isBatched: Bool
        if let batch = batchCmdBuf {
            cmdBuf = batch
            isBatched = true
        } else {
            guard let newBuf = queue.makeCommandBuffer() else {
                fatalError("[MetalEngine] Failed to create command buffer")
            }
            cmdBuf = newBuf
            isBatched = false
        }

        let encoder = getEncoder(for: cmdBuf, isBatched: isBatched)

        encoder.setComputePipelineState(pso)
        for (i, buf) in buffers.enumerated() {
            let offset = i < offsets.count ? offsets[i] : 0
            encoder.setBuffer(buf, offset: offset, index: i)
        }

        // Inline params via setBytes — no MTLBuffer allocation
        var p = params
        withUnsafeBytes(of: &p) { rawPtr in
            encoder.setBytes(rawPtr.baseAddress!, length: MemoryLayout<P>.size, index: paramsIndex)
        }

        encoder.dispatchThreads(threads, threadsPerThreadgroup: threadgroupSize)

        if !isBatched {
            encoder.endEncoding()
            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()
        }

        return cmdBuf
    }
}

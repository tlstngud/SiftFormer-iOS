// ============================================================================
// BaramNuri V2 — Mamba2 SSD Block (Swift + Metal, Optimized)
//
// Mamba2 State Space Duality implementation:
// 1. in_proj → z, xBC, dt_raw
// 2. Conv1d + SiLU (fused Metal kernel, 4 channels/thread)
// 3. Split → x_inner, B_ssm, C
// 4. Fused softplus(dt_raw + dt_bias) + Selective Scan (1 Metal dispatch)
// 5. RMSNorm * SiLU(z) (fused Metal kernel)
// 6. out_proj
//
// BUG FIX: Uses split_3way_f16 GPU kernel for splitting along last dimension.
// Tensor.slice() cannot split along the last dimension — it treats data as flat.
// Params via setBytes (no MTLBuffer allocation).
// ============================================================================

import Metal
import Foundation

public final class MambaBlock {
    // Model dimensions
    let dModel: Int      // 256
    let dState: Int      // 64
    let dConv: Int       // 4
    let expand: Int      // 2
    let dInner: Int      // 512
    let nheads: Int      // 8
    let headdim: Int     // 64
    let ngroups: Int     // 1
    let convDim: Int     // 640 (d_inner + 2 * ngroups * d_state)

    // Layers
    let inProj: Linear
    let outProj: Linear

    // Weights for Metal kernels (pre-processed)
    let convWeightFlipped: Tensor  // [conv_dim, d_conv] flipped
    let convBias: Tensor           // [conv_dim]
    let A: Tensor                  // [nheads] = -exp(A_log)
    let dtBias: Tensor             // [nheads]
    let D: Tensor                  // [nheads]
    let normWeight: Tensor         // [d_inner]

    private let engine = MetalEngine.shared

    public init(weights: WeightLoader, prefix: String,
                dModel: Int = 256, dState: Int = 64, dConv: Int = 4,
                expand: Int = 2, headdim: Int = 64, ngroups: Int = 1) {
        self.dModel = dModel
        self.dState = dState
        self.dConv = dConv
        self.expand = expand
        self.dInner = expand * dModel
        self.headdim = headdim
        self.nheads = dInner / headdim
        self.ngroups = ngroups
        self.convDim = dInner + 2 * ngroups * dState

        // Load weights
        self.inProj = Linear(
            weight: weights.tensor("\(prefix).mamba.in_proj.weight")!)
        self.outProj = Linear(
            weight: weights.tensor("\(prefix).mamba.out_proj.weight")!)

        // Pre-processed weights (from convert_weights.py)
        self.convWeightFlipped = weights.tensor("\(prefix).mamba.conv1d_weight_flipped")!
        self.convBias = weights.tensor("\(prefix).mamba.conv1d.bias")!
        self.A = weights.tensor("\(prefix).mamba.A")!
        self.dtBias = weights.tensor("\(prefix).mamba.dt_bias")!
        self.D = weights.tensor("\(prefix).mamba.D")!
        self.normWeight = weights.tensor("\(prefix).mamba.norm.weight")!
    }

    /// Forward pass: [B, L, dModel] → [B, L, dModel]
    public func forward(_ input: Tensor) -> Tensor {
        let B = input.shape[0]
        let L = input.shape[1]
        let BL = B * L

        // 1. Input projection: [B, L, 256] → [B, L, 1160]
        let proj = inProj.forward(input)

        // 2. Split proj along last dim into contiguous tensors.
        //    BUG FIX: Tensor.slice() cannot split along the last dimension —
        //    it treats data as flat, but the actual layout is [BL, 1160] row-major.
        //    We must use a GPU kernel to correctly extract each row's segments.
        let projTotalDim = dInner + convDim + nheads  // 1160
        let z = Tensor(shape: [B, L, dInner])
        let xBC = Tensor(shape: [B, L, convDim])
        let dtRaw = Tensor(shape: [B, L, nheads])
        engine.dispatch(
            "split_3way_f16",
            buffers: [proj.buffer, z.buffer, xBC.buffer, dtRaw.buffer],
            offsets: [proj.byteOffset, 0, 0, 0],
            params: SplitParams(
                BL: Int32(BL), D_total: Int32(projTotalDim),
                D1: Int32(dInner), D2: Int32(convDim), D3: Int32(nheads)),
            paramsIndex: 4,
            threads: MTLSize(width: projTotalDim, height: BL, depth: 1),
            threadgroupSize: MTLSize(width: min(projTotalDim, 256), height: 1, depth: 1)
        )

        // 3. Conv1d + SiLU (fused Metal kernel)
        let xBCConv = conv1dSilu(xBC, B: B, L: L)

        // 4. Split xBCConv along last dim into contiguous tensors.
        let convTotalDim = convDim
        let bcDim = ngroups * dState
        let xInner = Tensor(shape: [B, L, nheads, headdim])
        let bSSM = Tensor(shape: [B, L, ngroups, dState])
        let cSSM = Tensor(shape: [B, L, ngroups, dState])
        engine.dispatch(
            "split_3way_f16",
            buffers: [xBCConv.buffer, xInner.buffer, bSSM.buffer, cSSM.buffer],
            offsets: [xBCConv.byteOffset, 0, 0, 0],
            params: SplitParams(
                BL: Int32(BL), D_total: Int32(convTotalDim),
                D1: Int32(dInner), D2: Int32(bcDim), D3: Int32(bcDim)),
            paramsIndex: 4,
            threads: MTLSize(width: convTotalDim, height: BL, depth: 1),
            threadgroupSize: MTLSize(width: min(convTotalDim, 256), height: 1, depth: 1)
        )

        // 5. Fused softplus + selective scan (1 dispatch!)
        let y = selectiveScanFused(
            x: xInner, dtRaw: dtRaw, bSSM: bSSM, cSSM: cSSM,
            B: B, L: L)

        // 6. RMSNorm * SiLU(z) (fused Metal kernel)
        let yFlat = y.reshape([B, L, dInner])
        let gated = rmsnormSiluGate(y: yFlat, z: z, B: B, L: L)

        // 7. Output projection
        return outProj.forward(gated)
    }

    // MARK: - Metal Kernel Dispatches

    private func conv1dSilu(_ xBC: Tensor, B: Int, L: Int) -> Tensor {
        let output = Tensor(shape: [B, L, convDim])
        let params = Conv1dParams(
            batch_size: Int32(B), seq_len: Int32(L),
            channels: Int32(convDim), kernel_size: Int32(dConv))

        engine.dispatch(
            "depthwise_conv1d_silu_x4_f16",
            buffers: [xBC.buffer, convWeightFlipped.buffer, convBias.buffer, output.buffer],
            offsets: [xBC.byteOffset, 0, 0, 0],
            params: params, paramsIndex: 4,
            threads: MTLSize(width: B, height: L, depth: (convDim + 3) / 4),
            threadgroupSize: MTLSize(width: 1, height: 1, depth: min((convDim + 3) / 4, 256))
        )

        return output
    }

    private func selectiveScanFused(
        x: Tensor, dtRaw: Tensor, bSSM: Tensor, cSSM: Tensor,
        B: Int, L: Int
    ) -> Tensor {
        let output = Tensor(shape: [B, L, nheads, headdim])
        let params = ScanFusedParams(
            batch_size: Int32(B), seq_len: Int32(L), nheads: Int32(nheads))

        engine.dispatch(
            "selective_scan_f16_shared",
            buffers: [x.buffer, dtRaw.buffer, A.buffer, bSSM.buffer, cSSM.buffer,
                      D.buffer, output.buffer, dtBias.buffer],
            offsets: [x.byteOffset, dtRaw.byteOffset, 0, bSSM.byteOffset, cSSM.byteOffset,
                      0, 0, 0],
            params: params, paramsIndex: 8,
            threads: MTLSize(width: B, height: nheads, depth: headdim),
            threadgroupSize: MTLSize(width: 1, height: 1, depth: 64)
        )

        return output
    }

    private func rmsnormSiluGate(y: Tensor, z: Tensor, B: Int, L: Int) -> Tensor {
        let output = Tensor(shape: [B, L, dInner])
        let total = B * L
        let params = NormGateParams(
            batch_size: Int32(B), seq_len: Int32(L),
            dim: Int32(dInner), eps: 1e-5)

        engine.dispatch(
            "rmsnorm_silu_gate_tg_f16",
            buffers: [y.buffer, z.buffer, normWeight.buffer, output.buffer],
            offsets: [y.byteOffset, z.byteOffset, 0, 0],
            params: params, paramsIndex: 4,
            threads: MTLSize(width: total * 256, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: 256, height: 1, depth: 1)
        )

        return output
    }
}

// ============================================================================
// BaramNuri V2 — Complete Model (Swift + Metal)
//
// 6-Stage Pipeline:
//   Stage 0: PatchEmbed (im2col + Linear + pos embed + LayerNorm)
//   Stage 1: Spatial Mamba Filter (batched Mamba + gate + TopK)
//   Stage 2: Cached Transformer (batched attention)
//   Stage 3a: Temporal Mamba Compressor
//   Stage 3b: Spatial Mamba Selector
//   Stage 4: Classification (Transformer + mean pool + linear)
//
// All data layout operations use GPU kernels (no CPU loops).
// ============================================================================

import Metal
import Foundation

// MARK: - Stage 0: Patch Embedding

public final class PatchEmbed {
    let projLinear: Linear   // [dim, C*P*P] = [256, 768] with bias
    let posEmbed: Tensor     // [1, 196, dim]
    let norm: LayerNorm
    let gridSize: Int        // 14
    let numPatches: Int      // 196
    let dim: Int             // 256
    let patchSize: Int       // 16

    private let engine = MetalEngine.shared

    public init(weights: WeightLoader) {
        let config = weights.config
        self.dim = config.dim
        self.patchSize = config.patchSize
        self.gridSize = config.imageSize / config.patchSize
        self.numPatches = gridSize * gridSize

        let convWeight = weights.tensor("patch_embed.proj.weight")!
        let projWeight = convWeight.reshape([dim, 3 * patchSize * patchSize])
        let projBias = weights.tensor("patch_embed.proj.bias")!
        self.projLinear = Linear(weight: projWeight, bias: projBias)
        self.posEmbed = weights.tensor("patch_embed.pos_embed")!
        self.norm = LayerNorm(
            weight: weights.tensor("patch_embed.norm.weight")!,
            bias: weights.tensor("patch_embed.norm.bias")!)
    }

    /// Forward: [B*T, 3, 224, 224] → [B*T, 196, dim]
    /// Uses im2col + matmul (cuDNN-style convolution).
    public func forward(_ input: Tensor, batchSize: Int) -> Tensor {
        let B = batchSize

        // Step 1: im2col — extract patches into contiguous rows
        // [B, 3, 224, 224] → [B * 196, 768]
        let colSize = 3 * patchSize * patchSize  // 768
        let im2colOut = Tensor(shape: [B * numPatches, colSize])

        let im2colParams = Im2ColParams(
            B: Int32(B), C: 3, H: 224, W: 224,
            kH: Int32(patchSize), kW: Int32(patchSize),
            strideH: Int32(patchSize), strideW: Int32(patchSize),
            gridH: Int32(gridSize), gridW: Int32(gridSize))

        let ckTotal = 3 * patchSize  // 48 (C * kH)
        engine.dispatch(
            "im2col_stride_f16",
            buffers: [input.buffer, im2colOut.buffer],
            offsets: [input.byteOffset, 0],
            params: im2colParams, paramsIndex: 2,
            threads: MTLSize(width: B, height: numPatches, depth: ckTotal),
            threadgroupSize: MTLSize(width: 1, height: 4, depth: 48)
        )

        // Step 2: Linear projection via matmul
        // [B*196, 768] × [256, 768]^T → [B*196, 256] (+ bias)
        let projected = projLinear.forward(im2colOut)

        // Step 3: Reshape to [B, 196, dim] and add positional embedding
        let output = projected.reshape([B, numPatches, dim])
        let posParams = PosEmbedParams(
            B: Int32(B), N: Int32(numPatches), D: Int32(dim))
        engine.dispatch(
            "add_pos_embed_f16",
            buffers: [output.buffer, posEmbed.buffer],
            params: posParams, paramsIndex: 2,
            threads: MTLSize(width: B, height: numPatches, depth: dim),
            threadgroupSize: MTLSize(width: 1, height: min(numPatches, 16), depth: min(dim, 16))
        )

        // Step 4: LayerNorm
        return norm.forward(output)
    }
}

// MARK: - Stage 1: Spatial Mamba Filter

public final class SpatialMambaFilter {
    let mamba: MambaBlock
    let gateProj: Linear    // [dim+2] → [1]
    let norm: LayerNorm
    let targetTokens: Int   // 60
    let dim: Int

    private let engine = MetalEngine.shared

    public init(weights: WeightLoader, dim: Int = 256, targetTokens: Int = 60) {
        self.dim = dim
        self.targetTokens = targetTokens

        self.mamba = MambaBlock(weights: weights, prefix: "stage1.mamba")
        self.gateProj = Linear(
            weight: weights.tensor("stage1.gate_proj.weight")!,
            bias: weights.tensor("stage1.gate_proj.bias")!)
        self.norm = LayerNorm(
            weight: weights.tensor("stage1.norm.weight")!,
            bias: weights.tensor("stage1.norm.bias")!)
    }

    /// Forward: patches [B, T, 196, D] → filtered [B, T, K, D]
    public func forward(patches: Tensor, B: Int, T: Int) -> Tensor {
        let N = 196
        let K = targetTokens
        let BT = B * T

        let xFlat = patches.reshape([BT, N, dim])
        let xNormed = norm.forward(xFlat)
        let hAll = mamba.forward(xNormed)  // [B*T, N, D]

        // Fused: appendCoords + gateProj + sigmoid → 1 kernel
        let g = Tensor(shape: [BT, N])
        let fgParams = FusedGateParams(
            B: Int32(BT), N: Int32(N), D: Int32(dim), gridSize: 14)
        engine.dispatch(
            "fused_gate_coords_sigmoid_f16",
            buffers: [hAll.buffer, gateProj.weight.buffer, gateProj.bias!.buffer, g.buffer],
            offsets: [hAll.byteOffset, gateProj.weight.byteOffset, gateProj.bias!.byteOffset, 0],
            params: fgParams, paramsIndex: 4,
            threads: MTLSize(width: BT, height: N, depth: 1),
            threadgroupSize: MTLSize(width: 1, height: min(N, 256), depth: 1)
        )

        // TopK selection
        let topIndicesBuf = engine.makeBuffer(length: BT * K * 4)
        let topValues = Tensor(shape: [BT, K])
        let tkParams = TopKParams(B: Int32(BT), N: Int32(N), K: Int32(K))
        engine.dispatch(
            "topk_f16",
            buffers: [g.buffer, topIndicesBuf, topValues.buffer],
            params: tkParams, paramsIndex: 3,
            threads: MTLSize(width: BT, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: min(BT, 256), height: 1, depth: 1)
        )

        // Gather: select original patches weighted by gate
        let filteredFlat = Tensor(shape: [BT, K, dim])
        let gatherParams = GatherParams(
            B: Int32(BT), N: Int32(N), K: Int32(K), D: Int32(dim))
        engine.dispatch(
            "gather_weight_f16",
            buffers: [xFlat.buffer, topIndicesBuf, topValues.buffer, filteredFlat.buffer],
            offsets: [xFlat.byteOffset, 0, 0, 0],
            params: gatherParams, paramsIndex: 4,
            threads: MTLSize(width: BT, height: K, depth: 1),
            threadgroupSize: MTLSize(width: 1, height: min(K, 32), depth: 1)
        )

        return filteredFlat.reshape([B, T, K, dim])
    }
}

// MARK: - Stage 2: Transformer (Batched)

public final class TransformerLayer {
    let norm1: LayerNorm
    let wQKV: Linear         // [dim] → [dim*3]
    let outProj: Linear      // [dim] → [dim]
    let norm2: LayerNorm
    let ffnFC1: Linear       // [dim] → [dim*4]
    let ffnFC2: Linear       // [dim*4] → [dim]
    let dim: Int
    let heads: Int
    let headDim: Int
    let scale: Float

    private let engine = MetalEngine.shared

    public init(weights: WeightLoader, prefix: String, dim: Int = 256, heads: Int = 8) {
        self.dim = dim
        self.heads = heads
        self.headDim = dim / heads
        self.scale = 1.0 / sqrt(Float(headDim))

        self.norm1 = LayerNorm(
            weight: weights.tensor("\(prefix).norm1.weight")!,
            bias: weights.tensor("\(prefix).norm1.bias")!)
        self.wQKV = Linear(
            weight: weights.tensor("\(prefix).w_qkv.weight")!)
        self.outProj = Linear(
            weight: weights.tensor("\(prefix).out_proj.weight")!,
            bias: weights.tensor("\(prefix).out_proj.bias")!)
        self.norm2 = LayerNorm(
            weight: weights.tensor("\(prefix).norm2.weight")!,
            bias: weights.tensor("\(prefix).norm2.bias")!)
        self.ffnFC1 = Linear(
            weight: weights.tensor("\(prefix).ffn.0.weight")!,
            bias: weights.tensor("\(prefix).ffn.0.bias")!)
        self.ffnFC2 = Linear(
            weight: weights.tensor("\(prefix).ffn.3.weight")!,
            bias: weights.tensor("\(prefix).ffn.3.bias")!)
    }

    /// Forward: [B, N, dim] → [B, N, dim]
    public func forward(_ input: Tensor) -> Tensor {
        let B = input.shape[0]
        let N = input.shape[1]

        // Pre-norm + QKV projection
        let xNorm = norm1.forward(input)
        let qkv = wQKV.forward(xNorm)  // [B, N, dim*3]

        // GPU QKV split
        let q = Tensor(shape: [B * heads, N, headDim])
        let k = Tensor(shape: [B * heads, N, headDim])
        let v = Tensor(shape: [B * heads, N, headDim])
        let spParams = QKVSplitParams(
            B: Int32(B), N: Int32(N), heads: Int32(heads), headDim: Int32(headDim))
        engine.dispatch(
            "qkv_split_f16",
            buffers: [qkv.buffer, q.buffer, k.buffer, v.buffer],
            params: spParams, paramsIndex: 4,
            threads: MTLSize(width: B * heads, height: N, depth: headDim),
            threadgroupSize: MTLSize(width: 1, height: 1, depth: min(headDim, 64))
        )

        // Fused scaled dot-product attention
        let batchHeads = B * heads
        let attnOut = Tensor(shape: [batchHeads, N, headDim])
        let atParams = AttentionParams(
            batch: Int32(batchHeads), N: Int32(N),
            head_dim: Int32(headDim), scale: scale)
        engine.dispatch(
            "attention_fused_f16",
            buffers: [q.buffer, k.buffer, v.buffer, attnOut.buffer],
            params: atParams, paramsIndex: 4,
            threads: MTLSize(width: batchHeads, height: N, depth: 1),
            threadgroupSize: MTLSize(width: 1, height: min(N, 64), depth: 1)
        )

        // GPU reorder: [B*heads, N, headDim] → [B, N, dim]
        let attnReshaped = Tensor(shape: [B, N, dim])
        engine.dispatch(
            "attn_reorder_f16",
            buffers: [attnOut.buffer, attnReshaped.buffer],
            params: spParams, paramsIndex: 2,
            threads: MTLSize(width: B * heads, height: N, depth: headDim),
            threadgroupSize: MTLSize(width: 1, height: 1, depth: min(headDim, 64))
        )

        // Output projection + residual
        let projected = outProj.forward(attnReshaped)
        let x1 = ElementOps.add(input, projected)

        // FFN: norm2 → fc1 → GELU → fc2 + residual
        let h = norm2.forward(x1)
        let h1 = Activations.gelu(ffnFC1.forward(h))
        let h2 = ffnFC2.forward(h1)
        return ElementOps.add(x1, h2)
    }
}

public final class TransformerStage {
    let layers: [TransformerLayer]
    let finalNorm: LayerNorm

    public init(weights: WeightLoader, prefix: String, depth: Int = 2,
                dim: Int = 256, heads: Int = 8) {
        var layers: [TransformerLayer] = []
        for i in 0..<depth {
            layers.append(TransformerLayer(
                weights: weights, prefix: "\(prefix).layers.\(i)",
                dim: dim, heads: heads))
        }
        self.layers = layers
        self.finalNorm = LayerNorm(
            weight: weights.tensor("\(prefix).final_norm.weight")!,
            bias: weights.tensor("\(prefix).final_norm.bias")!)
    }

    public func forward(_ input: Tensor) -> Tensor {
        var x = input
        for layer in layers {
            x = layer.forward(x)
        }
        return finalNorm.forward(x)
    }
}

// MARK: - Stage 3a: Temporal Mamba Compressor

public final class TemporalMambaCompressor {
    let mamba: MambaBlock
    let norm: LayerNorm
    let gateProj: Linear
    let nSlots: Int         // 6
    let framesPerSlot: Int  // 5
    let dim: Int

    private let engine = MetalEngine.shared

    public init(weights: WeightLoader, nFrames: Int = 30, nSlots: Int = 6, dim: Int = 256) {
        self.nSlots = nSlots
        self.framesPerSlot = nFrames / nSlots
        self.dim = dim

        self.mamba = MambaBlock(weights: weights, prefix: "stage3a.mamba")
        self.norm = LayerNorm(
            weight: weights.tensor("stage3a.norm.weight")!,
            bias: weights.tensor("stage3a.norm.bias")!)
        self.gateProj = Linear(
            weight: weights.tensor("stage3a.gate_proj.weight")!,
            bias: weights.tensor("stage3a.gate_proj.bias")!)
    }

    /// Forward: [B, T, N, D] → [B, S, N, D]
    public func forward(_ tokens: Tensor, B: Int, T: Int, N: Int, D: Int) -> Tensor {
        let S = nSlots
        let FperS = framesPerSlot

        // Fused permute + LayerNorm: [B, T, N, D] → [B*N, T, D] with norm
        let xNormed = Tensor(shape: [B * N, T, D])
        let totalRows = B * N * T
        let fpnParams = FusedPermuteNormParams(
            B: Int32(B), T: Int32(T), N: Int32(N), D: Int32(D), eps: 1e-5)
        engine.dispatch(
            "fused_permute_layernorm_f16",
            buffers: [tokens.buffer, norm.weight.buffer, norm.bias.buffer, xNormed.buffer],
            offsets: [tokens.byteOffset, 0, 0, 0],
            params: fpnParams, paramsIndex: 4,
            threads: MTLSize(width: totalRows * 256, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: 256, height: 1, depth: 1)
        )

        let h = mamba.forward(xNormed)  // [B*N, T, D]

        // Fused gate: Linear[1,D] + sigmoid in 1 kernel
        let totalRows3a = B * N * T
        let g = Tensor(shape: [totalRows3a])
        let fl1Params = FusedLinear1Params(rows: Int32(totalRows3a), D: Int32(D))
        engine.dispatch(
            "fused_linear1_sigmoid_f16",
            buffers: [h.buffer, gateProj.weight.buffer, gateProj.bias!.buffer, g.buffer],
            offsets: [h.byteOffset, gateProj.weight.byteOffset, gateProj.bias!.byteOffset, 0],
            params: fl1Params, paramsIndex: 4,
            threads: MTLSize(width: totalRows3a, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: min(256, totalRows3a), height: 1, depth: 1)
        )

        // Fused weighted sum + permute: [B*N, S, D] → [B, S, N, D] directly
        let hReshaped = h.reshape([B * N, S, FperS, D])
        let gReshaped = g.reshape([B * N, S, FperS])

        let output = Tensor(shape: [B, S, N, D])
        let fwspParams = FusedWeightedSumPermuteParams(
            B: Int32(B), N: Int32(N), S: Int32(S), F: Int32(FperS), D: Int32(D))
        engine.dispatch(
            "fused_weighted_sum_permute_f16",
            buffers: [hReshaped.buffer, gReshaped.buffer, output.buffer],
            offsets: [hReshaped.byteOffset, gReshaped.byteOffset, 0],
            params: fwspParams, paramsIndex: 3,
            threads: MTLSize(width: B * N, height: S, depth: D),
            threadgroupSize: MTLSize(width: 1, height: 1, depth: min(D, 64))
        )

        return output
    }
}

// MARK: - Stage 3b: Spatial Mamba Selector

public final class SpatialMambaSelector {
    let mamba: MambaBlock
    let norm: LayerNorm
    let gateProj: Linear
    let targetTokens: Int  // 20
    let dim: Int

    private let engine = MetalEngine.shared

    public init(weights: WeightLoader, targetTokens: Int = 20, dim: Int = 256) {
        self.targetTokens = targetTokens
        self.dim = dim

        self.mamba = MambaBlock(weights: weights, prefix: "stage3b.mamba")
        self.norm = LayerNorm(
            weight: weights.tensor("stage3b.norm.weight")!,
            bias: weights.tensor("stage3b.norm.bias")!)
        self.gateProj = Linear(
            weight: weights.tensor("stage3b.gate_proj.weight")!,
            bias: weights.tensor("stage3b.gate_proj.bias")!)
    }

    /// Forward: [B, S, N, D] → [B, S, K, D]
    public func forward(_ tokens: Tensor, B: Int, S: Int, N: Int, D: Int) -> Tensor {
        let K = targetTokens
        let BS = B * S

        let x = tokens.reshape([BS, N, D])
        let xNorm = norm.forward(x)
        let h = mamba.forward(xNorm)  // [B*S, N, D]

        // Fused gate: Linear[1,D] + sigmoid in 1 kernel
        let totalRows3b = BS * N
        let g = Tensor(shape: [totalRows3b])
        let fl1Params = FusedLinear1Params(rows: Int32(totalRows3b), D: Int32(D))
        engine.dispatch(
            "fused_linear1_sigmoid_f16",
            buffers: [h.buffer, gateProj.weight.buffer, gateProj.bias!.buffer, g.buffer],
            offsets: [h.byteOffset, gateProj.weight.byteOffset, gateProj.bias!.byteOffset, 0],
            params: fl1Params, paramsIndex: 4,
            threads: MTLSize(width: totalRows3b, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: min(256, totalRows3b), height: 1, depth: 1)
        )

        // TopK
        let topIndicesBuf = engine.makeBuffer(length: BS * K * 4)
        let topValues = Tensor(shape: [BS, K])
        let tkParams = TopKParams(B: Int32(BS), N: Int32(N), K: Int32(K))
        engine.dispatch(
            "topk_f16",
            buffers: [g.buffer, topIndicesBuf, topValues.buffer],
            params: tkParams, paramsIndex: 3,
            threads: MTLSize(width: BS, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: min(BS, 256), height: 1, depth: 1)
        )

        // Gather + weight
        let selected = Tensor(shape: [BS, K, D])
        let gatherParams = GatherParams(
            B: Int32(BS), N: Int32(N), K: Int32(K), D: Int32(D))
        engine.dispatch(
            "gather_weight_f16",
            buffers: [x.buffer, topIndicesBuf, topValues.buffer, selected.buffer],
            offsets: [x.byteOffset, 0, 0, 0],
            params: gatherParams, paramsIndex: 4,
            threads: MTLSize(width: BS, height: K, depth: 1),
            threadgroupSize: MTLSize(width: 1, height: min(K, 32), depth: 1)
        )

        return selected.reshape([B, S, K, D])
    }
}

// MARK: - Stage 4: Classification

public final class ClassificationStage {
    let temporalPE: Tensor  // [S, D]
    let transformer: Stage4Transformer
    let headNorm: LayerNorm
    let classifier: Linear
    let nSlots: Int

    private let engine = MetalEngine.shared

    public init(weights: WeightLoader, nSlots: Int = 6, dim: Int = 256,
                heads: Int = 8, depth: Int = 2, numClasses: Int = 4) {
        self.nSlots = nSlots

        self.temporalPE = weights.tensor("stage4.temporal_pe")!
        self.transformer = Stage4Transformer(
            weights: weights, prefix: "stage4.transformer",
            depth: depth, dim: dim, heads: heads)
        self.headNorm = LayerNorm(
            weight: weights.tensor("stage4.head_norm.weight")!,
            bias: weights.tensor("stage4.head_norm.bias")!)
        self.classifier = Linear(
            weight: weights.tensor("stage4.classifier.weight")!,
            bias: weights.tensor("stage4.classifier.bias")!)
    }

    /// Forward: [B, S, K, D] → [B, numClasses]
    public func forward(_ tokens: Tensor, B: Int, S: Int, K: Int, D: Int) -> Tensor {
        // Add temporal PE in-place
        let tpeParams = TemporalPEParams(
            B: Int32(B), S: Int32(S), K: Int32(K), D: Int32(D))
        engine.dispatch(
            "add_temporal_pe_f16",
            buffers: [tokens.buffer, temporalPE.buffer],
            offsets: [tokens.byteOffset, 0],
            params: tpeParams, paramsIndex: 2,
            threads: MTLSize(width: B * S * K, height: D, depth: 1),
            threadgroupSize: MTLSize(width: 1, height: min(D, 256), depth: 1)
        )

        // Reshape: [B, S*K, D]
        let x = tokens.reshape([B, S * K, D])

        // Transformer
        let xOut = transformer.forward(x)

        // Layer norm
        let normed = headNorm.forward(xOut)

        // Mean pool: [B, S*K, D] → [B, D]
        let pooled = ElementOps.meanPool(normed, B: B, N: S * K, D: D)

        // Classifier: [B, D] → [B, numClasses]
        return classifier.forward(pooled)
    }
}

/// Stage4 Transformer.
public final class Stage4Transformer {
    let layers: [Stage4TransformerLayer]
    let finalNorm: LayerNorm

    public init(weights: WeightLoader, prefix: String, depth: Int = 2,
                dim: Int = 256, heads: Int = 8) {
        var layers: [Stage4TransformerLayer] = []
        for i in 0..<depth {
            layers.append(Stage4TransformerLayer(
                weights: weights, prefix: "\(prefix).layers.\(i)",
                dim: dim, heads: heads))
        }
        self.layers = layers
        self.finalNorm = LayerNorm(
            weight: weights.tensor("\(prefix).final_norm.weight")!,
            bias: weights.tensor("\(prefix).final_norm.bias")!)
    }

    public func forward(_ input: Tensor) -> Tensor {
        var x = input
        for layer in layers {
            x = layer.forward(x)
        }
        return finalNorm.forward(x)
    }
}

/// Stage4 Transformer Layer using GPU QKV split/reorder.
public final class Stage4TransformerLayer {
    let attnNorm: LayerNorm
    let attnQKV: Linear
    let attnProj: Linear
    let ffnNorm: LayerNorm
    let ffnFC1: Linear
    let ffnFC2: Linear
    let dim: Int
    let heads: Int
    let headDim: Int
    let scale: Float

    private let engine = MetalEngine.shared

    public init(weights: WeightLoader, prefix: String, dim: Int = 256, heads: Int = 8) {
        self.dim = dim
        self.heads = heads
        self.headDim = dim / heads
        self.scale = 1.0 / sqrt(Float(headDim))

        self.attnNorm = LayerNorm(
            weight: weights.tensor("\(prefix).attention.norm.weight")!,
            bias: weights.tensor("\(prefix).attention.norm.bias")!)
        self.attnQKV = Linear(
            weight: weights.tensor("\(prefix).attention.qkv.weight")!)
        self.attnProj = Linear(
            weight: weights.tensor("\(prefix).attention.proj.weight")!,
            bias: weights.tensor("\(prefix).attention.proj.bias")!)
        self.ffnNorm = LayerNorm(
            weight: weights.tensor("\(prefix).ffn.norm.weight")!,
            bias: weights.tensor("\(prefix).ffn.norm.bias")!)
        self.ffnFC1 = Linear(
            weight: weights.tensor("\(prefix).ffn.fc1.weight")!,
            bias: weights.tensor("\(prefix).ffn.fc1.bias")!)
        self.ffnFC2 = Linear(
            weight: weights.tensor("\(prefix).ffn.fc2.weight")!,
            bias: weights.tensor("\(prefix).ffn.fc2.bias")!)
    }

    public func forward(_ input: Tensor) -> Tensor {
        let B = input.shape[0]
        let N = input.shape[1]

        let xNorm = attnNorm.forward(input)
        let qkv = attnQKV.forward(xNorm)

        // GPU QKV split
        let q = Tensor(shape: [B * heads, N, headDim])
        let k = Tensor(shape: [B * heads, N, headDim])
        let v = Tensor(shape: [B * heads, N, headDim])
        let spParams = QKVSplitParams(
            B: Int32(B), N: Int32(N), heads: Int32(heads), headDim: Int32(headDim))
        engine.dispatch(
            "qkv_split_f16",
            buffers: [qkv.buffer, q.buffer, k.buffer, v.buffer],
            params: spParams, paramsIndex: 4,
            threads: MTLSize(width: B * heads, height: N, depth: headDim),
            threadgroupSize: MTLSize(width: 1, height: 1, depth: min(headDim, 64))
        )

        // Attention
        let batchHeads = B * heads
        let attnOut = Tensor(shape: [batchHeads, N, headDim])
        let atParams = AttentionParams(
            batch: Int32(batchHeads), N: Int32(N),
            head_dim: Int32(headDim), scale: scale)
        engine.dispatch(
            "attention_fused_f16",
            buffers: [q.buffer, k.buffer, v.buffer, attnOut.buffer],
            params: atParams, paramsIndex: 4,
            threads: MTLSize(width: batchHeads, height: N, depth: 1),
            threadgroupSize: MTLSize(width: 1, height: min(N, 64), depth: 1)
        )

        // GPU reorder
        let attnReshaped = Tensor(shape: [B, N, dim])
        engine.dispatch(
            "attn_reorder_f16",
            buffers: [attnOut.buffer, attnReshaped.buffer],
            params: spParams, paramsIndex: 2,
            threads: MTLSize(width: B * heads, height: N, depth: headDim),
            threadgroupSize: MTLSize(width: 1, height: 1, depth: min(headDim, 64))
        )

        let projected = attnProj.forward(attnReshaped)
        let x1 = ElementOps.add(input, projected)

        // FFN with pre-norm
        let h = ffnNorm.forward(x1)
        let h1 = Activations.gelu(ffnFC1.forward(h))
        let h2 = ffnFC2.forward(h1)
        return ElementOps.add(x1, h2)
    }
}

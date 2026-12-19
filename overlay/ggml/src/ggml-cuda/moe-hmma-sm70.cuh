#pragma once

#include "sm70-common.cuh"

// Volta (sm_70) HMMA.884 FP16 Tensor Core grouped MUL_MAT_ID prefill/verify kernels for IQ4_XS, Q4_K, MXFP4, NVFP4, etc.
// Zero extra VRAM, zero weight repacking, on-the-fly SMEM dequantization + f16_act_buf ping-pong reuse.
// Gated by LLAMA_SM70_MOE_HMMA=1 (opt-in, strictly for prefill / medium-large verify batches).
bool ggml_cuda_moe_hmma_sm70(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_tensor * x_scale = nullptr);

// Fused gate + up + SwiGLU for MUL_MAT_ID (shares A_f16 + expert grouping, writes F32 + ping-pong F16).
bool ggml_cuda_moe_hmma_sm70_gated(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_w,
        const ggml_tensor * up_w,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_tensor * gate_scale = nullptr,
        const ggml_tensor * up_scale   = nullptr);

// Fused non-gated MUL_MAT_ID + clamped ReLU^2 (NemoChonk Nano/Flash: (limit*tanh(x/limit))_+^2, writes F32 + ping-pong F16).
bool ggml_cuda_moe_hmma_sm70_relu_sqr(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up_w,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        float clamp_limit);

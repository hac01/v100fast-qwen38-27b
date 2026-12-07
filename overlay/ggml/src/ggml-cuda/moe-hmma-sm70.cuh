#pragma once

#include "common.cuh"

// Volta (sm_70) HMMA.884 FP16 Tensor Core grouped MUL_MAT_ID prefill kernels for IQ4_XS and Q4_K.
// Zero extra VRAM, zero weight repacking, on-the-fly SMEM dequantization + f16_act_buf ping-pong reuse.
// Gated by LLAMA_SM70_MOE_HMMA=1 (opt-in, strictly for prefill / medium-large batches).
bool ggml_cuda_moe_hmma_sm70(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst);

// Fused gate + up + SwiGLU for IQ4_XS MUL_MAT_ID (shares A_f16 + expert grouping, writes F32 + ping-pong F16).
bool ggml_cuda_moe_hmma_sm70_gated(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_w,
        const ggml_tensor * up_w,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst);

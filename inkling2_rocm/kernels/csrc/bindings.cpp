// PyTorch tensor validation and stream dispatch glue for the gfx942 HIP kernel library.
//
// Host C++ code stays strictly separated inside this .cpp translation unit so every
// device .hip file compiles cleanly with pure <hip/hip_runtime.h> headers and avoids
// missing Thrust includes inside bundled PyTorch ROCm wheels.

#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>

namespace inkling_hip {

// Kernel launchers defined inside fused_loop_ops.hip, quant_ste_ops.hip, and sink_relbias_attn.hip.

void launch_softcapped_swiglu_fwd(
    const void* gate_up, void* out, int64_t n_rows, int64_t inter_dim,
    double cap_g, double cap_u, bool is_bf16, hipStream_t stream);
void launch_softcapped_swiglu_bwd(
    const void* grad_out, const void* gate_up, void* grad_in, int64_t n_rows, int64_t inter_dim,
    double cap_g, double cap_u, bool is_bf16, hipStream_t stream);

void launch_block_attn_res_fwd(
    const void* block_states, const void* partial, const float* query,
    float* out, float* inv_rms, float* weights,
    int64_t N_tok, int M, int Q, int D, double eps, bool bs_bf16, bool p_bf16, hipStream_t stream);
void launch_block_attn_res_bwd(
    const float* d_out, const void* block_states, const void* partial, const float* query,
    const float* inv_rms, const float* weights,
    void* d_block_states, void* d_partial, float* d_query_partial,
    int64_t N_tok, int grid, int M, int Q, int D, bool bs_bf16, bool p_bf16, hipStream_t stream);

void launch_short_conv1d_fwd(
    const void* x, const float* w, const uint8_t* mask, void* out,
    int B, int S, int C, int K, bool is_bf16, bool mask_ndim3, hipStream_t stream);
void launch_short_conv1d_bwd(
    const void* grad_out, const void* x, const float* w, const uint8_t* mask,
    void* grad_x, float* grad_w, int B, int S, int C, int K, bool is_bf16, bool mask_ndim3, hipStream_t stream);

void launch_dynamic_short_conv1d_fwd(
    const void* x, const float* static_w, const float* dyn_w, const uint8_t* mask, void* out,
    int B, int S, int C, int H, int K, bool is_bf16, bool mask_ndim3, hipStream_t stream);
void launch_dynamic_short_conv1d_bwd(
    const void* grad_out, const void* x, const float* static_w, const float* dyn_w, const uint8_t* mask,
    void* grad_x, float* grad_static_w, float* grad_dyn_w,
    int B, int S, int C, int H, int K, bool is_bf16, bool mask_ndim3, hipStream_t stream);

void launch_softcap_ce_fwd_bf16(
    const uint16_t* raw_logits, const int64_t* targets, float* nll_out, float* lse_out,
    int64_t M, int64_t V, float softcap, hipStream_t stream);
void launch_softcap_ce_bwd_inplace_bf16(
    uint16_t* buf_logits, const int64_t* targets, const float* lse_in,
    int64_t M, int64_t V, float softcap, float grad_scale, hipStream_t stream);

void launch_nvfp4_dequant(
    const uint8_t* wu8, const uint8_t* scale_fp8_u8, const float* amax_f, const float* denom_f,
    uint16_t* out_bf16, int64_t E, int64_t R, int64_t PC, int64_t SC, int denom_len, hipStream_t stream);
void launch_nvfp4_ste_fake_quant(
    const void* w_in, float* amax_buf, void* out,
    int64_t E, int64_t elems_per_exp, bool is_bf16, hipStream_t stream);
void launch_mxfp8_ste_fake_quant(
    const void* w_in, void* out, int64_t total_elems, bool is_bf16, hipStream_t stream);

void launch_sink_relbias_attn_fwd(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    const void* rel_logits, const void* sinks, const uint8_t* k_mask, const int32_t* doc_ids,
    uint16_t* O, float* LSE,
    int B, int H_q, int H_kv, int S, int D, int R, int window, float attn_scale,
    bool rel_bf16, bool sink_bf16, hipStream_t stream);
void launch_sink_relbias_attn_bwd(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    const uint16_t* O, const uint16_t* dO,
    const void* rel_logits, const void* sinks, const float* LSE, const uint8_t* k_mask, const int32_t* doc_ids,
    uint16_t* dQ, uint16_t* dK, uint16_t* dV,
    void* d_rel_logits, void* d_sinks, float* D_buf,
    int B, int H_q, int H_kv, int S, int D, int R, int window, float attn_scale,
    bool rel_bf16, bool sink_bf16, hipStream_t stream);

// Softcapped SwiGLU host wrappers

torch::Tensor softcapped_swiglu_fwd(torch::Tensor gate_up, double cap_g, double cap_u) {
    TORCH_CHECK(gate_up.is_cuda(), "gate_up must reside on a ROCm/CUDA device");
    auto gu = gate_up.contiguous();
    int64_t last_dim = gu.size(-1);
    TORCH_CHECK(last_dim % 2 == 0, "Last dimension must be even for interleaved [gate, up]");
    int64_t inter_dim = last_dim / 2;
    int64_t n_rows = gu.numel() / last_dim;

    auto out_sizes = gu.sizes().vec();
    out_sizes.back() = inter_dim;

    auto stream = at::hip::getCurrentHIPStream().stream();
    if (gu.scalar_type() == torch::kBFloat16) {
        auto out = torch::empty(out_sizes, gu.options());
        launch_softcapped_swiglu_fwd(gu.data_ptr(), out.data_ptr(), n_rows, inter_dim, cap_g, cap_u, true, stream);
        return out;
    }
    auto gu_f = (gu.scalar_type() == torch::kFloat32) ? gu : gu.to(torch::kFloat32);
    auto out_f = torch::empty(out_sizes, gu_f.options());
    launch_softcapped_swiglu_fwd(gu_f.data_ptr(), out_f.data_ptr(), n_rows, inter_dim, cap_g, cap_u, false, stream);
    return (gu.scalar_type() == torch::kFloat32) ? out_f : out_f.to(gu.scalar_type());
}

torch::Tensor softcapped_swiglu_bwd(torch::Tensor grad_out, torch::Tensor gate_up, double cap_g, double cap_u) {
    TORCH_CHECK(gate_up.is_cuda() && grad_out.is_cuda(), "Tensors must reside on a ROCm/CUDA device");
    auto gu = gate_up.contiguous();
    auto go = grad_out.contiguous();
    int64_t last_dim = gu.size(-1);
    int64_t inter_dim = last_dim / 2;
    int64_t n_rows = gu.numel() / last_dim;

    auto stream = at::hip::getCurrentHIPStream().stream();
    if (gu.scalar_type() == torch::kBFloat16) {
        auto go_bf = (go.scalar_type() == torch::kBFloat16) ? go : go.to(torch::kBFloat16);
        auto grad_in = torch::empty_like(gu);
        launch_softcapped_swiglu_bwd(
            go_bf.data_ptr(), gu.data_ptr(), grad_in.data_ptr(), n_rows, inter_dim, cap_g, cap_u, true, stream);
        return grad_in;
    }
    auto go_f = (go.scalar_type() == torch::kFloat32) ? go : go.to(torch::kFloat32);
    auto gu_f = (gu.scalar_type() == torch::kFloat32) ? gu : gu.to(torch::kFloat32);
    auto gi_f = torch::empty_like(gu_f);
    launch_softcapped_swiglu_bwd(
        go_f.data_ptr(), gu_f.data_ptr(), gi_f.data_ptr(), n_rows, inter_dim, cap_g, cap_u, false, stream);
    return (gu.scalar_type() == torch::kFloat32) ? gi_f : gi_f.to(gu.scalar_type());
}

// Block Attention Residual host wrappers

std::vector<torch::Tensor> block_attn_res_fwd(
    torch::Tensor block_states, torch::Tensor partial, torch::Tensor query, double eps
) {
    TORCH_CHECK(block_states.is_cuda() && partial.is_cuda() && query.is_cuda());
    auto bs_c = block_states.contiguous();
    auto p_c = partial.contiguous();
    auto q_f = query.contiguous().to(torch::kFloat32);

    int M = static_cast<int>(bs_c.size(-2));
    int D = static_cast<int>(p_c.size(-1));
    int Q = (q_f.dim() == 1) ? 1 : static_cast<int>(q_f.size(0));
    int N = M + 1;
    TORCH_CHECK(N <= 16 && Q <= 8, "Depth count exceeds kernel limit MAX_BLOCKS=16 / MAX_QUERIES=8");
    int64_t N_tok = p_c.numel() / D;

    auto out_sizes = p_c.sizes().vec();
    out_sizes.pop_back();
    out_sizes.push_back(Q);
    out_sizes.push_back(D);

    auto out = torch::empty(out_sizes, p_c.options().dtype(torch::kFloat32));
    auto inv_rms = torch::empty({N_tok, N}, p_c.options().dtype(torch::kFloat32));
    auto weights = torch::empty({N_tok, Q, N}, p_c.options().dtype(torch::kFloat32));

    bool bs_bf16 = (bs_c.scalar_type() == torch::kBFloat16);
    bool p_bf16 = (p_c.scalar_type() == torch::kBFloat16);
    if (!bs_bf16) bs_c = bs_c.to(torch::kFloat32);
    if (!p_bf16) p_c = p_c.to(torch::kFloat32);

    auto stream = at::hip::getCurrentHIPStream().stream();
    launch_block_attn_res_fwd(
        bs_c.data_ptr(), p_c.data_ptr(), q_f.data_ptr<float>(),
        out.data_ptr<float>(), inv_rms.data_ptr<float>(), weights.data_ptr<float>(),
        N_tok, M, Q, D, eps, bs_bf16, p_bf16, stream);
    return {out, inv_rms, weights};
}

std::vector<torch::Tensor> block_attn_res_bwd(
    torch::Tensor d_out, torch::Tensor block_states, torch::Tensor partial,
    torch::Tensor query, torch::Tensor inv_rms, torch::Tensor weights
) {
    auto do_f = d_out.contiguous().to(torch::kFloat32);
    auto bs_c = block_states.contiguous();
    auto p_c = partial.contiguous();
    auto q_f = query.contiguous().to(torch::kFloat32);

    int M = static_cast<int>(bs_c.size(-2));
    int D = static_cast<int>(p_c.size(-1));
    int Q = (q_f.dim() == 1) ? 1 : static_cast<int>(q_f.size(0));
    int64_t N_tok = p_c.numel() / D;

    bool bs_bf16 = (bs_c.scalar_type() == torch::kBFloat16);
    bool p_bf16 = (p_c.scalar_type() == torch::kBFloat16);
    if (!bs_bf16) bs_c = bs_c.to(torch::kFloat32);
    if (!p_bf16) p_c = p_c.to(torch::kFloat32);

    auto d_bs = torch::empty_like(bs_c);
    auto d_p = torch::empty_like(p_c);
    if (N_tok == 0) {
        auto d_q = torch::zeros({Q, D}, q_f.options());
        if (query.dim() == 1) d_q = d_q.squeeze(0);
        return {d_bs.to(block_states.scalar_type()), d_p.to(partial.scalar_type()), d_q.to(query.scalar_type())};
    }

    // Persistent workgroups store partial query gradients per CTA and reduce them afterwards
    // without atomic contention; the register cached path overwrites every element cleanly.
    int grid = static_cast<int>(std::min<int64_t>(N_tok, 608));
    bool ptr_aligned = (reinterpret_cast<uintptr_t>(do_f.data_ptr()) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(bs_c.data_ptr()) % 8 == 0) &&
                       (reinterpret_cast<uintptr_t>(p_c.data_ptr()) % 8 == 0) &&
                       (reinterpret_cast<uintptr_t>(q_f.data_ptr()) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(d_bs.data_ptr()) % 8 == 0) &&
                       (reinterpret_cast<uintptr_t>(d_p.data_ptr()) % 8 == 0);
    bool use_fast_reg = (bs_bf16 && p_bf16 && ptr_aligned && Q <= 2 && D <= 3072 && (D % 4 == 0) &&
                         ((M + 1) * D * 2 <= 49152));
    auto d_q_partial = use_fast_reg
        ? torch::empty({grid, Q, D}, q_f.options())
        : torch::zeros({grid, Q, D}, q_f.options());
    if (use_fast_reg && (reinterpret_cast<uintptr_t>(d_q_partial.data_ptr()) % 16 != 0)) {
        d_q_partial.zero_();
    }
    auto stream = at::hip::getCurrentHIPStream().stream();

    launch_block_attn_res_bwd(
        do_f.data_ptr<float>(), bs_c.data_ptr(), p_c.data_ptr(),
        q_f.data_ptr<float>(), inv_rms.data_ptr<float>(), weights.data_ptr<float>(),
        d_bs.data_ptr(), d_p.data_ptr(), d_q_partial.data_ptr<float>(),
        N_tok, grid, M, Q, D, bs_bf16, p_bf16, stream);

    auto d_q = d_q_partial.sum(0);
    if (query.dim() == 1) d_q = d_q.squeeze(0);
    return {
        (block_states.scalar_type() == bs_c.scalar_type()) ? d_bs : d_bs.to(block_states.scalar_type()),
        (partial.scalar_type() == p_c.scalar_type()) ? d_p : d_p.to(partial.scalar_type()),
        (query.scalar_type() == torch::kFloat32) ? d_q : d_q.to(query.scalar_type()),
    };
}

// Causal ShortConv1D host wrappers

torch::Tensor short_conv1d_fwd(
    torch::Tensor x, torch::Tensor weight, c10::optional<torch::Tensor> conv_mask
) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda());
    auto xc = x.contiguous();
    auto wc = weight.contiguous().to(torch::kFloat32);
    int B = static_cast<int>(xc.size(0));
    int S = static_cast<int>(xc.size(1));
    int C = static_cast<int>(xc.size(2));
    int K = static_cast<int>(wc.size(-1));
    TORCH_CHECK(K <= 8, "Causal convolution kernel size must be <= 8");

    const uint8_t* mptr = nullptr;
    bool mask_ndim3 = false;
    torch::Tensor mc;
    if (conv_mask.has_value() && conv_mask.value().defined()) {
        mc = conv_mask.value().contiguous().to(torch::kUInt8);
        mptr = mc.data_ptr<uint8_t>();
        mask_ndim3 = (mc.dim() == 3);
    }

    auto stream = at::hip::getCurrentHIPStream().stream();
    if (xc.scalar_type() == torch::kBFloat16) {
        auto out = torch::empty_like(xc);
        launch_short_conv1d_fwd(xc.data_ptr(), wc.data_ptr<float>(), mptr, out.data_ptr(), B, S, C, K, true, mask_ndim3, stream);
        return out;
    }
    auto xf = (xc.scalar_type() == torch::kFloat32) ? xc : xc.to(torch::kFloat32);
    auto outf = torch::empty_like(xf);
    launch_short_conv1d_fwd(xf.data_ptr(), wc.data_ptr<float>(), mptr, outf.data_ptr(), B, S, C, K, false, mask_ndim3, stream);
    return (x.scalar_type() == torch::kFloat32) ? outf : outf.to(x.scalar_type());
}

std::vector<torch::Tensor> short_conv1d_bwd(
    torch::Tensor grad_out, torch::Tensor x, torch::Tensor weight, c10::optional<torch::Tensor> conv_mask
) {
    auto goc = grad_out.contiguous();
    auto xc = x.contiguous();
    auto wc = weight.contiguous().to(torch::kFloat32);
    int B = static_cast<int>(xc.size(0));
    int S = static_cast<int>(xc.size(1));
    int C = static_cast<int>(xc.size(2));
    int K = static_cast<int>(wc.size(-1));

    const uint8_t* mptr = nullptr;
    bool mask_ndim3 = false;
    torch::Tensor mc;
    if (conv_mask.has_value() && conv_mask.value().defined()) {
        mc = conv_mask.value().contiguous().to(torch::kUInt8);
        mptr = mc.data_ptr<uint8_t>();
        mask_ndim3 = (mc.dim() == 3);
    }

    auto grad_w = torch::zeros({C, K}, wc.options());
    auto stream = at::hip::getCurrentHIPStream().stream();
    if (xc.scalar_type() == torch::kBFloat16) {
        auto grad_x = torch::empty_like(xc);
        auto go_bf = (goc.scalar_type() == torch::kBFloat16) ? goc : goc.to(torch::kBFloat16);
        launch_short_conv1d_bwd(
            go_bf.data_ptr(), xc.data_ptr(), wc.data_ptr<float>(), mptr,
            grad_x.data_ptr(), grad_w.data_ptr<float>(), B, S, C, K, true, mask_ndim3, stream);
        return {grad_x, grad_w.view(weight.sizes()).to(weight.scalar_type())};
    }
    auto gof = (goc.scalar_type() == torch::kFloat32) ? goc : goc.to(torch::kFloat32);
    auto xf = (xc.scalar_type() == torch::kFloat32) ? xc : xc.to(torch::kFloat32);
    auto gxf = torch::empty_like(xf);
    launch_short_conv1d_bwd(
        gof.data_ptr(), xf.data_ptr(), wc.data_ptr<float>(), mptr,
        gxf.data_ptr(), grad_w.data_ptr<float>(), B, S, C, K, false, mask_ndim3, stream);
    return {
        (x.scalar_type() == torch::kFloat32) ? gxf : gxf.to(x.scalar_type()),
        grad_w.view(weight.sizes()).to(weight.scalar_type()),
    };
}

// Dynamic ShortConv1D host wrappers

torch::Tensor dynamic_short_conv1d_fwd(
    torch::Tensor x,
    torch::Tensor static_w,
    torch::Tensor dyn_w,
    c10::optional<torch::Tensor> conv_mask
) {
    TORCH_CHECK(x.is_cuda() && static_w.is_cuda() && dyn_w.is_cuda());
    auto xc = x.contiguous();
    auto swc = static_w.contiguous().to(torch::kFloat32);
    auto dwc = dyn_w.contiguous().to(torch::kFloat32);

    int B = static_cast<int>(xc.size(0));
    int S = static_cast<int>(xc.size(1));
    int C = static_cast<int>(xc.size(2));
    int H = static_cast<int>(dwc.size(2));
    int K = static_cast<int>(dwc.size(3));
    TORCH_CHECK(K <= 8 && C % H == 0, "Invalid dynamic_short_conv1d shape");

    const uint8_t* mptr = nullptr;
    bool mask_ndim3 = false;
    torch::Tensor mc;
    if (conv_mask.has_value() && conv_mask.value().defined()) {
        mc = conv_mask.value().contiguous().to(torch::kUInt8);
        mptr = mc.data_ptr<uint8_t>();
        mask_ndim3 = (mc.dim() == 3);
    }

    auto stream = at::hip::getCurrentHIPStream().stream();
    if (xc.scalar_type() == torch::kBFloat16) {
        auto out = torch::empty_like(xc);
        launch_dynamic_short_conv1d_fwd(
            xc.data_ptr(), swc.data_ptr<float>(), dwc.data_ptr<float>(), mptr,
            out.data_ptr(), B, S, C, H, K, true, mask_ndim3, stream);
        return out;
    }
    auto xf = (xc.scalar_type() == torch::kFloat32) ? xc : xc.to(torch::kFloat32);
    auto outf = torch::empty_like(xf);
    launch_dynamic_short_conv1d_fwd(
        xf.data_ptr(), swc.data_ptr<float>(), dwc.data_ptr<float>(), mptr,
        outf.data_ptr(), B, S, C, H, K, false, mask_ndim3, stream);
    return (x.scalar_type() == torch::kFloat32) ? outf : outf.to(x.scalar_type());
}

std::vector<torch::Tensor> dynamic_short_conv1d_bwd(
    torch::Tensor grad_out,
    torch::Tensor x,
    torch::Tensor static_w,
    torch::Tensor dyn_w,
    c10::optional<torch::Tensor> conv_mask
) {
    auto goc = grad_out.contiguous();
    auto xc = x.contiguous();
    auto swc = static_w.contiguous().to(torch::kFloat32);
    auto dwc = dyn_w.contiguous().to(torch::kFloat32);

    int B = static_cast<int>(xc.size(0));
    int S = static_cast<int>(xc.size(1));
    int C = static_cast<int>(xc.size(2));
    int H = static_cast<int>(dwc.size(2));
    int K = static_cast<int>(dwc.size(3));

    const uint8_t* mptr = nullptr;
    bool mask_ndim3 = false;
    torch::Tensor mc;
    if (conv_mask.has_value() && conv_mask.value().defined()) {
        mc = conv_mask.value().contiguous().to(torch::kUInt8);
        mptr = mc.data_ptr<uint8_t>();
        mask_ndim3 = (mc.dim() == 3);
    }

    auto g_sw = torch::zeros({K, C}, swc.options());
    auto g_dw = torch::empty({B, S, H, K}, dwc.options());
    auto stream = at::hip::getCurrentHIPStream().stream();

    if (xc.scalar_type() == torch::kBFloat16) {
        auto gx = torch::empty_like(xc);
        auto go_bf = (goc.scalar_type() == torch::kBFloat16) ? goc : goc.to(torch::kBFloat16);
        launch_dynamic_short_conv1d_bwd(
            go_bf.data_ptr(), xc.data_ptr(), swc.data_ptr<float>(), dwc.data_ptr<float>(), mptr,
            gx.data_ptr(), g_sw.data_ptr<float>(), g_dw.data_ptr<float>(),
            B, S, C, H, K, true, mask_ndim3, stream);
        return {gx, g_sw.to(static_w.scalar_type()), g_dw.to(dyn_w.scalar_type())};
    }
    auto gof = (goc.scalar_type() == torch::kFloat32) ? goc : goc.to(torch::kFloat32);
    auto xf = (xc.scalar_type() == torch::kFloat32) ? xc : xc.to(torch::kFloat32);
    auto gxf = torch::empty_like(xf);
    launch_dynamic_short_conv1d_bwd(
        gof.data_ptr(), xf.data_ptr(), swc.data_ptr<float>(), dwc.data_ptr<float>(), mptr,
        gxf.data_ptr(), g_sw.data_ptr<float>(), g_dw.data_ptr<float>(),
        B, S, C, H, K, false, mask_ndim3, stream);
    return {
        (x.scalar_type() == torch::kFloat32) ? gxf : gxf.to(x.scalar_type()),
        g_sw.to(static_w.scalar_type()),
        g_dw.to(dyn_w.scalar_type()),
    };
}

// Fused Softcap Cross-Entropy host wrappers

std::vector<torch::Tensor> softcap_ce_fwd(
    torch::Tensor raw_logits, torch::Tensor targets, double softcap
) {
    TORCH_CHECK(raw_logits.is_cuda() && targets.is_cuda(), "Tensors must reside on GPU");
    auto lc = raw_logits.contiguous().to(torch::kBFloat16);
    auto tc = targets.contiguous().to(torch::kInt64);
    int64_t M = lc.size(0);
    int64_t V = lc.size(1);

    auto nll = torch::empty({M}, lc.options().dtype(torch::kFloat32));
    auto lse = torch::empty({M}, lc.options().dtype(torch::kFloat32));
    auto stream = at::hip::getCurrentHIPStream().stream();
    launch_softcap_ce_fwd_bf16(
        reinterpret_cast<const uint16_t*>(lc.data_ptr()),
        tc.data_ptr<int64_t>(),
        nll.data_ptr<float>(),
        lse.data_ptr<float>(),
        M, V, static_cast<float>(softcap), stream);
    return {nll, lse};
}

torch::Tensor softcap_ce_bwd_inplace(
    torch::Tensor buf_logits, torch::Tensor targets, torch::Tensor lse, double softcap, double grad_scale
) {
    TORCH_CHECK(buf_logits.is_cuda() && buf_logits.is_contiguous() && buf_logits.scalar_type() == torch::kBFloat16,
                "buf_logits must be contiguous BF16 GPU tensor");
    auto tc = targets.contiguous().to(torch::kInt64);
    auto lsec = lse.contiguous().to(torch::kFloat32);
    int64_t M = buf_logits.size(0);
    int64_t V = buf_logits.size(1);

    auto stream = at::hip::getCurrentHIPStream().stream();
    launch_softcap_ce_bwd_inplace_bf16(
        reinterpret_cast<uint16_t*>(buf_logits.data_ptr()),
        tc.data_ptr<int64_t>(),
        lsec.data_ptr<float>(),
        M, V, static_cast<float>(softcap), static_cast<float>(grad_scale), stream);
    return buf_logits;
}

// Low bit quantization host wrappers

torch::Tensor nvfp4_dequant(
    torch::Tensor weight_u8, torch::Tensor scale_fp8, torch::Tensor amax, torch::Tensor denom
) {
    TORCH_CHECK(weight_u8.is_cuda() && weight_u8.dim() == 3);
    auto wu8 = weight_u8.contiguous();
    auto s_u8 = scale_fp8.view(torch::kUInt8).contiguous();
    auto amax_f = amax.contiguous().to(torch::kFloat32);
    auto denom_f = denom.contiguous().to(torch::kFloat32);

    int64_t E = wu8.size(0);
    int64_t R = wu8.size(1);
    int64_t PC = wu8.size(2);
    int64_t C = PC * 2;
    int64_t SC = s_u8.size(2);
    int denom_len = static_cast<int>(denom_f.numel());

    auto out = torch::empty({E, R, C}, wu8.options().dtype(torch::kBFloat16));
    auto stream = at::hip::getCurrentHIPStream().stream();
    launch_nvfp4_dequant(
        wu8.data_ptr<uint8_t>(), s_u8.data_ptr<uint8_t>(),
        amax_f.data_ptr<float>(), denom_f.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        E, R, PC, SC, denom_len, stream);
    return out;
}

torch::Tensor nvfp4_ste_fake_quant(torch::Tensor weight) {
    TORCH_CHECK(weight.is_cuda() && weight.dim() == 3, "Expected 3D GPU tensor [E, R, C]");
    TORCH_CHECK(weight.size(-1) % 16 == 0, "Last dimension must be divisible by 16");
    auto wc = weight.contiguous();
    bool is_bf16 = (wc.scalar_type() == torch::kBFloat16);
    auto w_in = (is_bf16 || wc.scalar_type() == torch::kFloat32) ? wc : wc.to(torch::kFloat32);

    int64_t E = w_in.size(0);
    int64_t elems_per_exp = w_in.size(1) * w_in.size(2);
    // Seed per expert absmax floor with 1e-12 before Pass 1 atomicMax reductions.
    auto amax = torch::full({E}, 1e-12f, w_in.options().dtype(torch::kFloat32));
    auto out = torch::empty_like(w_in);

    auto stream = at::hip::getCurrentHIPStream().stream();
    launch_nvfp4_ste_fake_quant(
        w_in.data_ptr(), amax.data_ptr<float>(), out.data_ptr(), E, elems_per_exp, is_bf16, stream);
    return (out.scalar_type() == weight.scalar_type()) ? out : out.to(weight.scalar_type());
}

torch::Tensor mxfp8_ste_fake_quant(torch::Tensor weight) {
    TORCH_CHECK(weight.is_cuda() && weight.size(-1) % 32 == 0, "Last dimension must be divisible by 32");
    auto wc = weight.contiguous();
    bool is_bf16 = (wc.scalar_type() == torch::kBFloat16);
    auto w_in = (is_bf16 || wc.scalar_type() == torch::kFloat32) ? wc : wc.to(torch::kFloat32);

    int64_t total = w_in.numel();
    auto out = torch::empty_like(w_in);

    auto stream = at::hip::getCurrentHIPStream().stream();
    launch_mxfp8_ste_fake_quant(w_in.data_ptr(), out.data_ptr(), total, is_bf16, stream);
    return (out.scalar_type() == weight.scalar_type()) ? out : out.to(weight.scalar_type());
}

// Fused CDNA3 MFMA Sink + Relative Bias Attention host wrappers

std::vector<torch::Tensor> sink_relbias_attn_fwd(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    c10::optional<torch::Tensor> rel_logits,
    torch::Tensor sinks,
    c10::optional<torch::Tensor> k_mask,
    int64_t sliding_window,
    double attn_scale,
    c10::optional<torch::Tensor> doc_ids = c10::nullopt
) {
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda() && sinks.is_cuda());
    auto Qc = Q.contiguous().to(torch::kBFloat16);
    auto Kc = K.contiguous().to(torch::kBFloat16);
    auto Vc = V.contiguous().to(torch::kBFloat16);

    int B = static_cast<int>(Qc.size(0));
    int H_q = static_cast<int>(Qc.size(1));
    int S = static_cast<int>(Qc.size(2));
    int D = static_cast<int>(Qc.size(3));
    int H_kv = static_cast<int>(Kc.size(1));
    TORCH_CHECK(D == 64 || D == 128, "MFMA attention kernel supports head_dim 64 or 128 only");
    TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");

    auto sc = sinks.contiguous();
    bool sink_bf16 = (sc.scalar_type() == torch::kBFloat16);
    if (!sink_bf16 && sc.scalar_type() != torch::kFloat32) sc = sc.to(torch::kFloat32);

    const void* rel_ptr = nullptr;
    bool rel_bf16 = false;
    int R = 0;
    torch::Tensor rel_c;
    if (rel_logits.has_value() && rel_logits.value().defined()) {
        rel_c = rel_logits.value().contiguous();
        rel_bf16 = (rel_c.scalar_type() == torch::kBFloat16);
        if (!rel_bf16 && rel_c.scalar_type() != torch::kFloat32) rel_c = rel_c.to(torch::kFloat32);
        rel_ptr = rel_c.data_ptr();
        R = static_cast<int>(rel_c.size(-1));
    }

    const uint8_t* km_ptr = nullptr;
    torch::Tensor km_c;
    if (k_mask.has_value() && k_mask.value().defined()) {
        km_c = k_mask.value().contiguous().to(torch::kUInt8);
        km_ptr = km_c.data_ptr<uint8_t>();
    }

    const int32_t* doc_ptr = nullptr;
    torch::Tensor doc_c;
    if (doc_ids.has_value() && doc_ids.value().defined()) {
        doc_c = doc_ids.value().contiguous().to(torch::kInt32);
        doc_ptr = doc_c.data_ptr<int32_t>();
    }

    // Kernel writes output directly in [B, S, H_q, D] layout ready for GatedOutputProjection.
    auto O = torch::empty({B, S, H_q, D}, Qc.options());
    auto LSE = torch::empty({B, H_q, S}, Qc.options().dtype(torch::kFloat32));

    auto stream = at::hip::getCurrentHIPStream().stream();
    launch_sink_relbias_attn_fwd(
        reinterpret_cast<const uint16_t*>(Qc.data_ptr()),
        reinterpret_cast<const uint16_t*>(Kc.data_ptr()),
        reinterpret_cast<const uint16_t*>(Vc.data_ptr()),
        rel_ptr, sc.data_ptr(), km_ptr, doc_ptr,
        reinterpret_cast<uint16_t*>(O.data_ptr()), LSE.data_ptr<float>(),
        B, H_q, H_kv, S, D, R, static_cast<int>(sliding_window), static_cast<float>(attn_scale),
        rel_bf16, sink_bf16, stream);
    return {O, LSE};
}

std::vector<torch::Tensor> sink_relbias_attn_bwd(
    torch::Tensor dO,
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    torch::Tensor O,
    torch::Tensor LSE,
    c10::optional<torch::Tensor> rel_logits,
    torch::Tensor sinks,
    c10::optional<torch::Tensor> k_mask,
    int64_t sliding_window,
    double attn_scale,
    c10::optional<torch::Tensor> doc_ids = c10::nullopt
) {
    auto dOc = dO.contiguous().to(torch::kBFloat16);
    auto Qc = Q.contiguous().to(torch::kBFloat16);
    auto Kc = K.contiguous().to(torch::kBFloat16);
    auto Vc = V.contiguous().to(torch::kBFloat16);
    auto Oc = O.contiguous().to(torch::kBFloat16);
    auto LSEc = LSE.contiguous().to(torch::kFloat32);

    int B = static_cast<int>(Qc.size(0));
    int H_q = static_cast<int>(Qc.size(1));
    int S = static_cast<int>(Qc.size(2));
    int D = static_cast<int>(Qc.size(3));
    int H_kv = static_cast<int>(Kc.size(1));
    TORCH_CHECK(D == 64 || D == 128, "MFMA attention kernel supports head_dim 64 or 128 only");

    auto sc = sinks.contiguous();
    bool sink_bf16 = (sc.scalar_type() == torch::kBFloat16);
    if (!sink_bf16 && sc.scalar_type() != torch::kFloat32) sc = sc.to(torch::kFloat32);

    const void* rel_ptr = nullptr;
    void* drel_ptr = nullptr;
    bool rel_bf16 = false;
    int R = 0;
    torch::Tensor rel_c;
    torch::Tensor d_rel;
    if (rel_logits.has_value() && rel_logits.value().defined()) {
        rel_c = rel_logits.value().contiguous();
        rel_bf16 = (rel_c.scalar_type() == torch::kBFloat16);
        if (!rel_bf16 && rel_c.scalar_type() != torch::kFloat32) rel_c = rel_c.to(torch::kFloat32);
        rel_ptr = rel_c.data_ptr();
        R = static_cast<int>(rel_c.size(-1));
        // Zero initialize because positions beyond valid causal distances contribute zero gradient.
        d_rel = torch::zeros_like(rel_c);
        drel_ptr = d_rel.data_ptr();
    } else {
        d_rel = torch::empty({0}, Qc.options());
    }

    const uint8_t* km_ptr = nullptr;
    torch::Tensor km_c;
    if (k_mask.has_value() && k_mask.value().defined()) {
        km_c = k_mask.value().contiguous().to(torch::kUInt8);
        km_ptr = km_c.data_ptr<uint8_t>();
    }

    const int32_t* doc_ptr = nullptr;
    torch::Tensor doc_c;
    if (doc_ids.has_value() && doc_ids.value().defined()) {
        doc_c = doc_ids.value().contiguous().to(torch::kInt32);
        doc_ptr = doc_c.data_ptr<int32_t>();
    }

    auto dQ = torch::empty_like(Qc);
    auto dK = torch::empty_like(Kc);
    auto dV = torch::empty_like(Vc);
    auto d_sinks = torch::empty_like(sc);
    auto D_buf = torch::empty({B, H_q, S}, Qc.options().dtype(torch::kFloat32));

    auto stream = at::hip::getCurrentHIPStream().stream();
    launch_sink_relbias_attn_bwd(
        reinterpret_cast<const uint16_t*>(Qc.data_ptr()),
        reinterpret_cast<const uint16_t*>(Kc.data_ptr()),
        reinterpret_cast<const uint16_t*>(Vc.data_ptr()),
        reinterpret_cast<const uint16_t*>(Oc.data_ptr()),
        reinterpret_cast<const uint16_t*>(dOc.data_ptr()),
        rel_ptr, sc.data_ptr(), LSEc.data_ptr<float>(), km_ptr, doc_ptr,
        reinterpret_cast<uint16_t*>(dQ.data_ptr()),
        reinterpret_cast<uint16_t*>(dK.data_ptr()),
        reinterpret_cast<uint16_t*>(dV.data_ptr()),
        drel_ptr, d_sinks.data_ptr(), D_buf.data_ptr<float>(),
        B, H_q, H_kv, S, D, R, static_cast<int>(sliding_window), static_cast<float>(attn_scale),
        rel_bf16, sink_bf16, stream);

    return {
        dQ.to(Q.scalar_type()),
        dK.to(K.scalar_type()),
        dV.to(V.scalar_type()),
        (rel_logits.has_value() && rel_logits.value().defined() && d_rel.scalar_type() != rel_logits.value().scalar_type())
            ? d_rel.to(rel_logits.value().scalar_type())
            : d_rel,
        (d_sinks.scalar_type() != sinks.scalar_type()) ? d_sinks.to(sinks.scalar_type()) : d_sinks,
    };
}

}  // namespace inkling_hip

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("softcapped_swiglu_fwd", &inkling_hip::softcapped_swiglu_fwd, "Fused SoftcappedSwiGLU forward (gfx942)");
    m.def("softcapped_swiglu_bwd", &inkling_hip::softcapped_swiglu_bwd, "Fused SoftcappedSwiGLU backward (gfx942)");
    m.def("block_attn_res_fwd", &inkling_hip::block_attn_res_fwd, "Fused BlockAttnRes forward (gfx942)");
    m.def("block_attn_res_bwd", &inkling_hip::block_attn_res_bwd, "Fused BlockAttnRes backward (gfx942)");
    m.def("short_conv1d_fwd", &inkling_hip::short_conv1d_fwd, "Fused causal ShortConv1D forward (gfx942)");
    m.def("short_conv1d_bwd", &inkling_hip::short_conv1d_bwd, "Fused causal ShortConv1D backward (gfx942)");
    m.def("dynamic_short_conv1d_fwd", &inkling_hip::dynamic_short_conv1d_fwd, "Fused head-grouped DynamicShortConv1D forward (gfx942)");
    m.def("dynamic_short_conv1d_bwd", &inkling_hip::dynamic_short_conv1d_bwd, "Fused head-grouped DynamicShortConv1D backward (gfx942)");
    m.def("softcap_ce_fwd", &inkling_hip::softcap_ce_fwd, "Fused BF16 Softcap + Online Softmax Cross-Entropy forward (gfx942)");
    m.def("softcap_ce_bwd_inplace", &inkling_hip::softcap_ce_bwd_inplace, "Fused BF16 Softcap + Cross-Entropy in-place backward (gfx942)");
    m.def("nvfp4_dequant", &inkling_hip::nvfp4_dequant, "Vectorized NVFP4 dequantize (gfx942)");
    m.def("nvfp4_ste_fake_quant", &inkling_hip::nvfp4_ste_fake_quant, "Fused NVFP4 STE fake quantize (gfx942)");
    m.def("mxfp8_ste_fake_quant", &inkling_hip::mxfp8_ste_fake_quant, "Fused MXFP8 STE fake quantize (gfx942)");
    m.def(
        "sink_relbias_attn_fwd",
        &inkling_hip::sink_relbias_attn_fwd,
        "CDNA3 MFMA fused Sink and RelBias FlashAttention forward (gfx942)",
        py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("rel_logits"), py::arg("sinks"),
        py::arg("k_mask"), py::arg("sliding_window"), py::arg("attn_scale"),
        py::arg("doc_ids") = py::none()
    );
    m.def(
        "sink_relbias_attn_bwd",
        &inkling_hip::sink_relbias_attn_bwd,
        "CDNA3 MFMA fused Sink and RelBias FlashAttention backward (gfx942)",
        py::arg("dO"), py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("O"), py::arg("LSE"),
        py::arg("rel_logits"), py::arg("sinks"), py::arg("k_mask"),
        py::arg("sliding_window"), py::arg("attn_scale"),
        py::arg("doc_ids") = py::none()
    );
}

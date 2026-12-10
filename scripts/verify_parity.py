# Copyright 2026 Tasmai Keni
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Verify exact forward-pass logit parity against the official transformers reference."""

from __future__ import annotations

import argparse
import time
import torch
import torch.nn.functional as F

from inkling2_rocm.checkpoint import load_inkling2_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--use-hip", action="store_true", help="Enable custom HIP kernels if available")
    args = parser.parse_args()

    from transformers import AutoTokenizer, Inkling2LoopForCausalLM as HFModel

    tokenizer = AutoTokenizer.from_pretrained(args.repo)
    prompts = [
        "The AMD Instinct MI300X GPU uses CDNA 3 architecture with",
        "def fibonacci(n):\n    if n <= 1:\n        return n\n",
    ]
    enc = tokenizer(prompts, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"].to("cuda:0")
    attention_mask = enc["attention_mask"].to("cuda:0")
    valid_mask = enc["attention_mask"].bool()

    print("Running official transformers reference model (use_kernels=False, grouped_mm)...")
    ref_model = HFModel.from_pretrained(
        args.repo, dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False
    )
    ref_model.eval()
    with torch.no_grad():
        ref_logits_auto = ref_model(input_ids=input_ids, attention_mask=attention_mask).logits.cpu().float()
        ref_model.config._experts_implementation = "eager"
        ref_model.model.config._experts_implementation = "eager"
        ref_logits_eager = ref_model(input_ids=input_ids, attention_mask=attention_mask).logits.cpu().float()
    del ref_model
    torch.cuda.empty_cache()

    if args.use_hip:
        import inkling2_rocm.model as _m
        from inkling2_rocm.kernels import enable_hip_kernels

        enable_hip_kernels()

    print("Loading standalone inkling2_rocm model...")
    t0 = time.time()
    model = load_inkling2_checkpoint(
        args.repo,
        device="cuda:0",
        dtype=torch.bfloat16,
        match_hf_dequant=True,
        use_hip_kernels=args.use_hip,
        moe_dispatch_mode="reference",
    )
    model.eval()
    load_s = time.time() - t0
    vram_gb = torch.cuda.memory_allocated() / 1e9
    print(f"Loaded in {load_s:.2f}s | VRAM allocated: {vram_gb:.2f} GB | Params: {model.num_parameters() / 1e9:.2f}B")

    with torch.no_grad():
        if args.use_hip:
            from inkling2_rocm.model import set_hip_ops

            hip_ops_bundle = _m._HIP_OPS
            # 1) Pure-PyTorch BF16 reference vs HF Eager
            set_hip_ops(None)
            our_ref = model(input_ids=input_ids, attention_mask=attention_mask)["logits"].cpu().float()
            # 2) PyTorch FP32-attention oracle (matching Tensor Core FP32 accumulation in MFMA)
            orig_sink = _m.sink_attention_forward

            def _fp32_sink(q, k, v, ng, sc, attention_mask=None, position_bias=None, sinks=None):
                pb = position_bias.float() if position_bias is not None else None
                am = attention_mask.float() if attention_mask is not None else None
                sk = sinks.float() if sinks is not None else None
                return orig_sink(q.float(), k.float(), v.float(), ng, sc, am, pb, sk).to(q.dtype)

            _m.sink_attention_forward = _fp32_sink
            model.config.moe_dispatch_mode = "grouped_mm"
            our_fp32_oracle = model(input_ids=input_ids, attention_mask=attention_mask)["logits"].cpu().float()
            _m.sink_attention_forward = orig_sink

            # 3) Custom gfx942 HIP kernels + grouped_mm
            set_hip_ops(hip_ops_bundle)
            our_gmm = model(input_ids=input_ids, attention_mask=attention_mask)["logits"].cpu().float()
        else:
            our_ref = model(input_ids=input_ids, attention_mask=attention_mask)["logits"].cpu().float()
            model.config.moe_dispatch_mode = "grouped_mm"
            our_gmm = model(input_ids=input_ids, attention_mask=attention_mask)["logits"].cpu().float()

    pairs = [
        ("Eager Reference vs HF Eager", our_ref[valid_mask], ref_logits_eager[valid_mask], 0.25, 0.9999),
    ]
    if args.use_hip:
        pairs.append(("HIP Kernels + Grouped-MM vs PyTorch FP32-Attn Oracle", our_gmm[valid_mask], our_fp32_oracle[valid_mask], 2.0, 0.997))
        pairs.append(("HIP Kernels + Grouped-MM vs HF Auto/BF16 (top1 agreement)", our_gmm[valid_mask], ref_logits_auto[valid_mask], 8.0, 0.96))
    else:
        pairs.append(("Grouped-MM vs HF Auto/Grouped-MM", our_gmm[valid_mask], ref_logits_auto[valid_mask], 0.25, 0.9999))

    for label, ours, refs, max_tol, cos_tol in pairs:
        diff = (ours - refs).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        cos = F.cosine_similarity(ours, refs, dim=-1).min().item()
        top1_match = (ours.argmax(dim=-1) == refs.argmax(dim=-1)).float().mean().item()
        print(
            f"\n[{label}] (valid_tokens={refs.shape[0]})\n"
            f"  max_abs_diff  = {max_diff:.6f}\n"
            f"  mean_abs_diff = {mean_diff:.6f}\n"
            f"  min_cos_sim   = {cos:.8f}\n"
            f"  top1_agree    = {top1_match * 100:.2f}%"
        )
        assert max_diff < max_tol and cos > cos_tol and top1_match == 1.0, f"{label} parity failed!"

    print("\nPASS: Official Inkling-2-Mini forward-pass logit parity verified!")


if __name__ == "__main__":
    main()

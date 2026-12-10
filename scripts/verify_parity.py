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
        our_ref = model(input_ids=input_ids, attention_mask=attention_mask)["logits"].cpu().float()
        model.config.moe_dispatch_mode = "grouped_mm"
        our_gmm = model(input_ids=input_ids, attention_mask=attention_mask)["logits"].cpu().float()

    for label, ours, refs in [
        ("Eager Reference vs HF Eager", our_ref[valid_mask], ref_logits_eager[valid_mask]),
        ("Grouped-MM vs HF Auto/Grouped-MM", our_gmm[valid_mask], ref_logits_auto[valid_mask]),
    ]:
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
        assert max_diff < 0.25 and cos > 0.9999 and top1_match == 1.0, f"{label} parity failed!"

    print("\nPASS: Official Inkling-2-Mini forward-pass logit parity verified!")


if __name__ == "__main__":
    main()

"""Benchmark stateful AR vs DSpark speculative decoding and varloop scaling on MI300X."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from inkling2_rocm.checkpoint import load_inkling2_checkpoint, load_inkling2_multimodal_checkpoint
from inkling2_rocm.generate import generate_chat
from inkling2_rocm.kernels import enable_hip_kernels


def _bench_pair(
    name: str,
    model,
    dspark,
    tokenizer,
    messages: list[dict],
    *,
    max_new_tokens: int,
    reasoning_effort: str = "none",
    num_loop_passes: int | None = None,
) -> dict:
    # Warmup first on short slice if needed handled before caller, then measure AR vs DSpark.
    res_ar = generate_chat(
        model,
        tokenizer,
        messages,
        reasoning_effort=reasoning_effort,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        use_dspark=False,
        num_loop_passes=num_loop_passes,
        skip_special_tokens=False,
    )
    res_sp = generate_chat(
        model,
        tokenizer,
        messages,
        reasoning_effort=reasoning_effort,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        use_dspark=True,
        mtp=dspark,
        num_loop_passes=num_loop_passes,
        skip_special_tokens=False,
    )
    ar_ids = res_ar.generated_ids[0].tolist()
    sp_ids = res_sp.generated_ids[0].tolist()
    prefix_match = 0
    for a, b in zip(ar_ids, sp_ids):
        if a == b:
            prefix_match += 1
        else:
            break
    speedup = res_sp.stats.decode_tokens_per_sec / max(res_ar.stats.decode_tokens_per_sec, 1e-6)
    print(
        f"[{name}] tok={res_ar.stats.tokens_generated} prefill={res_ar.stats.prefill_tokens} | "
        f"AR: {res_ar.stats.decode_tokens_per_sec:.2f} tok/s (KV={res_ar.stats.kv_cache_mb:.1f} MB) | "
        f"DSpark: {res_sp.stats.decode_tokens_per_sec:.2f} tok/s ({speedup:.2f}x, "
        f"acc_rate={res_sp.stats.acceptance_rate*100:.1f}%, mean_acc={res_sp.stats.mean_accepted_per_step:.2f}/7) | "
        f"greedy_prefix_match={prefix_match}/{len(ar_ids)}"
    )
    return {
        "prompt_type": name,
        "prefill_tokens": res_ar.stats.prefill_tokens,
        "tokens_generated": res_ar.stats.tokens_generated,
        "ar_decode_tok_s": round(res_ar.stats.decode_tokens_per_sec, 2),
        "dspark_decode_tok_s": round(res_sp.stats.decode_tokens_per_sec, 2),
        "speedup": round(speedup, 3),
        "acceptance_rate": round(res_sp.stats.acceptance_rate, 4),
        "mean_accepted_per_step": round(res_sp.stats.mean_accepted_per_step, 3),
        "spec_steps": res_sp.stats.spec_steps,
        "kv_cache_mb": round(res_ar.stats.kv_cache_mb, 2),
        "greedy_prefix_match": prefix_match,
        "greedy_exact": prefix_match == len(ar_ids),
        "sample_text": (res_sp.text or "")[:240],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark AR vs DSpark speculative decoding and varloop scaling on MI300X")
    p.add_argument("--repo", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--varloop-repo", default="thinkingmachines/TML-d24-varloop-research")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--skip-varloop", action="store_true")
    p.add_argument("--out-json", default="runs/bench_generate.json")
    args = p.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    enable_hip_kernels()
    tokenizer = AutoTokenizer.from_pretrained(args.repo)

    print(f"Loading 26.4B multimodal {args.repo} + DSpark MTP (mtp.safetensors)...")
    model = load_inkling2_multimodal_checkpoint(
        args.repo,
        device="cuda:0",
        dtype=torch.bfloat16,
        match_hf_dequant=False,
        use_hip_kernels=True,
        moe_dispatch_mode="grouped_mm",
        load_mtp=True,
    )
    dspark = model.mtp
    model.eval()
    if dspark is not None:
        dspark.eval()

    chart_ds = load_dataset("HuggingFaceM4/ChartQA", split="val[:1]")
    chart_row = chart_ds[0]

    prompts = [
        (
            "Text",
            [{"role": "user", "content": "Explain clearly why recurrent transformer loop passes reduce parameter memory compared to unrolled depth."}],
        ),
        (
            "Code",
            [{"role": "user", "content": "Write a concise Python function `binary_search(nums, target)` returning the index or -1, with docstring."}],
        ),
        (
            "Multimodal (ChartQA)",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": chart_row["image"]},
                        {"type": "text", "text": f"{chart_row['query']} Answer concisely."},
                    ],
                }
            ],
        ),
    ]

    # Warmup short generation cleanly before timed comparisons.
    _ = generate_chat(
        model,
        tokenizer,
        prompts[0][1],
        reasoning_effort="none",
        max_new_tokens=12,
        temperature=0.0,
        use_dspark=True,
        mtp=dspark,
    )

    spec_results = []
    for pname, msgs in prompts:
        spec_results.append(
            _bench_pair(
                pname,
                model,
                dspark,
                tokenizer,
                msgs,
                max_new_tokens=args.max_new_tokens,
                reasoning_effort="none",
            )
        )

    del model, dspark
    torch.cuda.empty_cache()

    varloop_results = []
    if not args.skip_varloop:
        print(f"\nLoading {args.varloop_repo} for variable-loop pass (1..5) decode scaling...")
        vtok = AutoTokenizer.from_pretrained(args.varloop_repo)
        vmodel = load_inkling2_checkpoint(
            args.varloop_repo,
            device="cuda:0",
            dtype=torch.bfloat16,
            match_hf_dequant=False,
            use_hip_kernels=True,
            moe_dispatch_mode="grouped_mm",
        )
        vmodel.eval()
        v_msgs = [{"role": "user", "content": "Summarize how sliding window attention interacts with global attention layers."}]
        _ = generate_chat(vmodel, vtok, v_msgs, reasoning_effort="none", max_new_tokens=8, num_loop_passes=1)
        for passes in (1, 2, 3, 4, 5):
            r = generate_chat(
                vmodel,
                vtok,
                v_msgs,
                reasoning_effort="none",
                max_new_tokens=48,
                temperature=0.0,
                use_dspark=False,
                num_loop_passes=passes,
            )
            eff_l = 24 + (passes - 1) * vmodel.config.num_loop_layers
            print(
                f"  [Varloop passes={passes} eff={eff_l}L] decode={r.stats.decode_tokens_per_sec:.2f} tok/s | "
                f"KV={r.stats.kv_cache_mb:.1f} MB ({r.stats.sliding_cache_layers} SWA / {r.stats.full_cache_layers} full)"
            )
            varloop_results.append(
                {
                    "passes": passes,
                    "effective_layers": eff_l,
                    "decode_tok_s": round(r.stats.decode_tokens_per_sec, 2),
                    "kv_cache_mb": round(r.stats.kv_cache_mb, 2),
                    "sliding_cache_layers": r.stats.sliding_cache_layers,
                    "full_cache_layers": r.stats.full_cache_layers,
                }
            )

    payload = {
        "repo": args.repo,
        "varloop_repo": args.varloop_repo,
        "dspark_speculative": spec_results,
        "varloop_decode_scaling": varloop_results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"Saved generation benchmark JSON to {out_p}")


if __name__ == "__main__":
    main()

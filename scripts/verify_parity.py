"""Verify forward pass logit parity against the official Hugging Face transformers model."""

from __future__ import annotations

import argparse
import time
import torch
import torch.nn.functional as F

from inkling2_rocm.checkpoint import load_inkling2_checkpoint


def verify_text_parity(repo: str, use_hip: bool) -> None:
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM as HFModel

    tokenizer = AutoTokenizer.from_pretrained(repo)
    # Include both plain prose and indented Python source with varying sequence lengths so padding masks are exercised.
    prompts = [
        "The AMD Instinct MI300X GPU uses CDNA 3 architecture with",
        "def fibonacci(n):\n    if n <= 1:\n        return n\n",
    ]
    enc = tokenizer(prompts, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"].to("cuda:0")
    attention_mask = enc["attention_mask"].to("cuda:0")
    valid_mask = enc["attention_mask"].bool()

    print("Running official transformers reference model (use_kernels=False, grouped_mm)...")
    ref_model = HFModel.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False)
    ref_model.eval()
    with torch.no_grad():
        ref_logits_auto = ref_model(input_ids=input_ids, attention_mask=attention_mask).logits.cpu().float()
        ref_model.config._experts_implementation = "eager"
        ref_model.model.config._experts_implementation = "eager"
        ref_logits_eager = ref_model(input_ids=input_ids, attention_mask=attention_mask).logits.cpu().float()
    del ref_model
    torch.cuda.empty_cache()

    if use_hip:
        import inkling2_rocm.model as _m
        from inkling2_rocm.kernels import enable_hip_kernels

        enable_hip_kernels()

    print("Loading standalone inkling2_rocm model...")
    t0 = time.time()
    model = load_inkling2_checkpoint(
        repo,
        device="cuda:0",
        dtype=torch.bfloat16,
        match_hf_dequant=True,
        use_hip_kernels=use_hip,
        moe_dispatch_mode="reference",
    )
    model.eval()
    load_s = time.time() - t0
    vram_gb = torch.cuda.memory_allocated() / 1e9
    print(f"Loaded in {load_s:.2f}s | VRAM allocated: {vram_gb:.2f} GB")

    with torch.no_grad():
        if use_hip:
            from inkling2_rocm.model import set_hip_ops

            hip_ops_bundle = _m._HIP_OPS
            set_hip_ops(None)
            our_ref = model(input_ids=input_ids, attention_mask=attention_mask)["logits"].cpu().float()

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

            set_hip_ops(hip_ops_bundle)
            our_gmm = model(input_ids=input_ids, attention_mask=attention_mask)["logits"].cpu().float()
        else:
            our_ref = model(input_ids=input_ids, attention_mask=attention_mask)["logits"].cpu().float()
            model.config.moe_dispatch_mode = "grouped_mm"
            our_gmm = model(input_ids=input_ids, attention_mask=attention_mask)["logits"].cpu().float()

    pairs = [
        ("Eager Reference vs HF Eager", our_ref[valid_mask], ref_logits_eager[valid_mask], 0.25, 0.9999),
    ]
    if use_hip:
        pairs.append(("HIP Kernels + Grouped MM vs PyTorch FP32 Attn Oracle", our_gmm[valid_mask], our_fp32_oracle[valid_mask], 2.0, 0.997))
        pairs.append(("HIP Kernels + Grouped MM vs HF Auto BF16 (top 1 agreement)", our_gmm[valid_mask], ref_logits_auto[valid_mask], 8.0, 0.96))
    else:
        pairs.append(("Grouped MM vs HF Auto Grouped MM", our_gmm[valid_mask], ref_logits_auto[valid_mask], 0.25, 0.9999))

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

    print("\nPASS: Official Inkling-2-Mini text forward logit parity verified!")


def verify_multimodal_parity(repo: str, use_hip: bool) -> None:
    import gc
    from PIL import Image, ImageDraw
    from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration as HFMMModel
    from inkling2_rocm.checkpoint import load_inkling2_multimodal_checkpoint
    from inkling2_rocm.model import set_hip_ops
    from inkling2_rocm.vision import Inkling2ImageProcessor, Inkling2MultimodalProcessor

    im_wide = Image.new("RGB", (220, 110), (245, 248, 252))
    draw = ImageDraw.Draw(im_wide)
    for idx, h in enumerate([30, 75, 50, 90, 62]):
        draw.rectangle([15 + idx * 40, 100 - h, 42 + idx * 40, 100], fill=(30 + idx * 40, 90, 210 - idx * 30))

    im_tall = Image.new("RGBA", (95, 175), (250, 250, 250, 0))
    d2 = ImageDraw.Draw(im_tall)
    d2.ellipse([10, 15, 85, 90], fill=(220, 60, 50, 220))
    d2.rectangle([20, 105, 75, 160], fill=(40, 160, 90, 180))

    prompts = [
        [{"role": "user", "content": [{"type": "image", "image": im_wide}, {"type": "text", "text": "Which bar is tallest?"}]}],
        [{"role": "user", "content": [{"type": "image", "image": im_wide}, {"type": "image", "image": im_tall}, {"type": "text", "text": "Compare the two images."}]}],
    ]
    hf_proc = AutoProcessor.from_pretrained(repo)
    hf_batches = [
        hf_proc.apply_chat_template(p, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        for p in prompts
    ]

    print("Running official transformers multimodal Inkling2LoopForConditionalGeneration...")
    hf_model = HFMMModel.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False)
    hf_model.eval()
    hf_ref = []
    with torch.no_grad():
        for b in hf_batches:
            bd = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
            vis_out = hf_model.get_image_features(bd["pixel_values"], bd["image_grid_thw"], return_dict=True)
            out = hf_model(**bd)
            hf_ref.append({
                "pooler": torch.cat(vis_out.pooler_output).cpu().float(),
                "logits": out.logits[0].cpu().float(),
            })
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    if use_hip:
        from inkling2_rocm.kernels import enable_hip_kernels

        enable_hip_kernels()

    print("Loading standalone inkling2_rocm multimodal model...")
    mm_proc = Inkling2MultimodalProcessor(hf_proc.tokenizer, Inkling2ImageProcessor())
    model = load_inkling2_multimodal_checkpoint(
        repo,
        device="cuda:0",
        dtype=torch.bfloat16,
        match_hf_dequant=True,
        use_hip_kernels=use_hip,
        moe_dispatch_mode="grouped_mm",
    )
    model.eval()

    with torch.no_grad():
        for i, p in enumerate(prompts):
            b = mm_proc.prepare_messages(p, reasoning_effort="high")
            assert torch.equal(b["input_ids"], hf_batches[i]["input_ids"])
            assert torch.equal(b["image_grid_thw"], hf_batches[i]["image_grid_thw"])
            assert (b["pixel_values"] - hf_batches[i]["pixel_values"]).abs().max().item() < 1e-6

            out = model(
                input_ids=b["input_ids"].cuda(),
                pixel_values=b["pixel_values"].cuda(),
                image_grid_thw=b["image_grid_thw"],
            )
            our_vis = out["image_outputs"]["pooler_output"].cpu().float()
            our_logits = out["logits"][0].cpu().float()
            ref_vis = hf_ref[i]["pooler"]
            ref_logits = hf_ref[i]["logits"]

            vis_cos = F.cosine_similarity(our_vis, ref_vis, dim=-1).min().item()
            last_cos = F.cosine_similarity(our_logits[-1], ref_logits[-1], dim=0).item()
            text_mask = b["input_ids"][0].cpu() != model.config.image_token_id
            text_min_cos = F.cosine_similarity(our_logits[text_mask], ref_logits[text_mask], dim=-1).min().item()
            top1_last = (our_logits[-1].argmax() == ref_logits[-1].argmax()).item()
            print(
                f"\n[Multimodal Prompt {i}] (seq_len={our_logits.shape[0]}, vis_tokens={our_vis.shape[0]})\n"
                f"  vision_min_cos   = {vis_cos:.6f}\n"
                f"  text_min_cos     = {text_min_cos:.6f}\n"
                f"  last_tok_cos     = {last_cos:.6f}\n"
                f"  last_tok_top1_eq = {top1_last}"
            )
            assert vis_cos > 0.999 and text_min_cos > 0.98 and last_cos > 0.999 and top1_last

    print("\nPASS: Official Inkling-2-Mini multimodal vision + decoder parity verified!")


def verify_varloop_parity(repo: str, use_hip: bool, passes_list: tuple[int, ...] = (1, 2, 3, 4, 5)) -> None:
    import gc
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM as HFVarloopModel

    tok = AutoTokenizer.from_pretrained(repo)
    prompt = "The AMD MI300X CDNA 3 accelerator achieves variable-depth reasoning using"
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()

    print(f"Checking variable-loop HF parity for {repo} across passes {passes_list}...")
    hf_model = HFVarloopModel.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False)
    hf_model.eval()
    hf_ref = {}
    with torch.no_grad():
        for p in passes_list:
            hf_model.config.loop_num_passes = p
            hf_model.model.config.loop_num_passes = p
            hf_ref[p] = hf_model(ids).logits[0].cpu().float()
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    if use_hip:
        from inkling2_rocm.kernels import enable_hip_kernels

        enable_hip_kernels()

    model = load_inkling2_checkpoint(
        repo,
        device="cuda:0",
        dtype=torch.bfloat16,
        match_hf_dequant=True,
        use_hip_kernels=use_hip,
        moe_dispatch_mode="grouped_mm",
    )
    model.eval()
    assert model.config.is_varloop, f"Expected is_varloop=True in {repo}"

    with torch.no_grad():
        for p in passes_list:
            ours = model(ids, num_loop_passes=p)["logits"][0].cpu().float()
            refs = hf_ref[p]
            cos_min = F.cosine_similarity(ours, refs, dim=-1).min().item()
            cos_last = F.cosine_similarity(ours[-1], refs[-1], dim=0).item()
            top1 = (ours[-1].argmax() == refs[-1].argmax()).item()
            eff = 24 + (p - 1) * model.config.num_loop_layers
            print(
                f"  [Varloop passes={p} eff_layers={eff}] "
                f"min_cos={cos_min:.6f} last_cos={cos_last:.6f} top1_eq={top1}"
            )
            assert cos_last > 0.999 and top1

    print("\nPASS: Variable-loop forward logit parity verified across all pass counts!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check official Inkling-2-Mini forward logit parity")
    parser.add_argument("--repo", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--use-hip", action="store_true", help="Enable custom HIP kernels if available")
    parser.add_argument("--text", action="store_true", help="Run text-only causal LM parity check")
    parser.add_argument("--multimodal", action="store_true", help="Run multimodal vision+decoder parity check")
    parser.add_argument("--varloop", action="store_true", help="Run TML-d24-varloop-research multi-pass check")
    parser.add_argument("--all", action="store_true", help="Run text, multimodal, and varloop parity checks")
    args = parser.parse_args()

    run_all = args.all
    ran_any = False
    if run_all or args.text or (not args.multimodal and not args.varloop):
        verify_text_parity(args.repo, args.use_hip)
        ran_any = True
    if run_all or args.multimodal:
        verify_multimodal_parity(args.repo, args.use_hip)
        ran_any = True
    if run_all or args.varloop:
        var_repo = "thinkingmachines/TML-d24-varloop-research" if (run_all or args.repo == "thinkingmachines/Inkling-2-Mini") else args.repo
        verify_varloop_parity(var_repo, args.use_hip)
        ran_any = True
    assert ran_any


if __name__ == "__main__":
    main()

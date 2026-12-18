#!/usr/bin/env python3
"""End-to-end correctness check of tinyllm against reference implementations.

For one model directory this runs:

1. the tokenizer differential test against Hugging Face `tokenizers`;
2. logits for several prompts from Hugging Face `transformers` (PyTorch,
   float32) and from tinyllm in f32, q8_0 and q4_0;
3. a check that batched prefill and token-by-token decoding through the KV
   cache give the same logits;
4. greedy generation, token by token, compared with `transformers`;
5. optionally, the same prompts through llama.cpp at f32, q8_0 and q4_0, so
   quantised accuracy can be compared like for like.

It writes a JSON file and a Markdown table, and exits non-zero if any check
fails its threshold.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).parent))
from compare_logits import compare  # noqa: E402

PROMPTS = {
    "prose": "The history of the printing press begins in the fifteenth century, when Johannes Gutenberg",
    "code": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:\n        return n\n",
    "facts": "Q: What is the capital of France?\nA: Paris.\nQ: What is the capital of Japan?\nA:",
    "numbers": "In 2023, the company reported revenue of $4.2 billion, up 17% from 3.6 billion in 2022, and",
}

# Thresholds. f32 must agree with PyTorch to float32 rounding. Quantised
# formats are judged in probability space (mean KL divergence per token): with
# llama.cpp available, against llama.cpp's own error in the same format;
# without it, against loose absolute bounds.
THRESHOLDS = {
    "f32": {"max_abs": 1e-3, "min_top1": 1.0},
    "q8_0": {"max_kl": 0.05},
    "q4_0": {"max_kl": 0.5},
}
# tinyllm's KL may exceed llama.cpp's by at most this factor (plus 1e-4).
KL_VS_LLAMA_CPP = 1.25
GENERATE_TOKENS = 48


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def tinyllm_logits(binary, model, ids, weights, out, incremental=False, threads=None):
    cmd = [binary, "logits", "--model", model, "--weights", weights, "--ids", ",".join(map(str, ids)), "--out", out]
    if incremental:
        cmd.append("--incremental")
    if threads:
        cmd += ["--threads", str(threads)]
    run(cmd)
    return np.load(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--binary", default="target/release/tinyllm")
    ap.add_argument("--llama-cpp", help="llama.cpp checkout built by scripts/setup_llama_cpp.sh")
    ap.add_argument("--assume-pre", help="passed to convert_gguf.py for synthetic test tokenizers")
    ap.add_argument("--out", default="results/verify")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="tinyllm-verify-"))
    report = {"model": args.model, "checks": {}}
    failures = []

    # 1. Tokenizer.
    tok_json = work / "tokenizer.json"
    r = subprocess.run([sys.executable, str(Path(__file__).parent / "check_tokenizer.py"), "--model", args.model,
                        "--binary", args.binary, "--json", str(tok_json)], capture_output=True, text=True)
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr, file=sys.stderr)
    report["checks"]["tokenizer"] = json.loads(tok_json.read_text()) if tok_json.exists() else {}
    if r.returncode != 0:
        failures.append("tokenizer mismatches")
        print(r.stderr, file=sys.stderr)

    # 2. Reference logits and greedy continuations from transformers.
    if args.threads:
        torch.set_num_threads(args.threads)
    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    ref_model = LlamaForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="eager").eval()
    prompt_ids = {k: tok.encode(p).ids for k, p in PROMPTS.items()}
    ref_logits, ref_gen = {}, {}
    with torch.inference_mode():
        for k, ids in prompt_ids.items():
            x = torch.tensor([ids])
            ref_logits[k] = ref_model(x).logits[0].float().numpy()
            out = ref_model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=GENERATE_TOKENS,
                                     do_sample=False, eos_token_id=None, pad_token_id=0)
            ref_gen[k] = out[0, len(ids):].tolist()

    # 3. tinyllm logits per format, aggregated over prompts.
    def aggregate(per_prompt):
        return {
            "max_abs_diff": max(m["max_abs_diff"] for m in per_prompt),
            "rel_rms_error": float(np.mean([m["rel_rms_error"] for m in per_prompt])),
            "top1_agreement": float(np.mean([m["top1_agreement"] for m in per_prompt])),
            "kl_mean": float(np.mean([m["kl_mean"] for m in per_prompt])),
            "kl_max": max(m["kl_max"] for m in per_prompt),
            "positions": sum(m["positions"] for m in per_prompt),
        }

    logits_report = {}
    for fmt in ("f32", "q8_0", "q4_0"):
        per = []
        for k, ids in prompt_ids.items():
            got = tinyllm_logits(args.binary, args.model, ids, fmt, str(work / f"{fmt}-{k}.npy"), threads=args.threads)
            per.append(compare(ref_logits[k], got))
        agg = aggregate(per)
        logits_report[f"tinyllm {fmt}"] = agg
        t = THRESHOLDS[fmt]
        if "max_abs" in t and agg["max_abs_diff"] > t["max_abs"]:
            failures.append(f"{fmt}: max |diff| {agg['max_abs_diff']:.3g} > {t['max_abs']}")
        if "min_top1" in t and agg["top1_agreement"] < t["min_top1"]:
            failures.append(f"{fmt}: top-1 agreement {agg['top1_agreement']:.3f} < {t['min_top1']}")
        if "max_kl" in t and not args.llama_cpp and agg["kl_mean"] > t["max_kl"]:
            failures.append(f"{fmt}: mean KL {agg['kl_mean']:.3g} > {t['max_kl']}")

    # 4. Batched prefill vs token-by-token decode through the KV cache.
    k0 = next(iter(prompt_ids))
    batch = tinyllm_logits(args.binary, args.model, prompt_ids[k0], "f32", str(work / "batch.npy"), threads=args.threads)
    inc = tinyllm_logits(args.binary, args.model, prompt_ids[k0], "f32", str(work / "inc.npy"), incremental=True,
                         threads=args.threads)
    kv = compare(batch, inc)
    report["checks"]["kv_cache_batch_vs_incremental_max_abs_diff"] = kv["max_abs_diff"]
    if kv["max_abs_diff"] > 1e-4:
        failures.append(f"KV cache: batched and incremental logits differ by {kv['max_abs_diff']:.3g}")

    # 5. Greedy generation, f32, compared token by token.
    gen_report = {}
    for k in PROMPTS:
        cmd = [args.binary, "generate", "--model", args.model, "--weights", "f32", "--prompt", PROMPTS[k],
               "-n", str(GENERATE_TOKENS), "--json"]
        if args.threads:
            cmd += ["--threads", str(args.threads)]
        got = json.loads(run(cmd).stdout.strip().splitlines()[-1])
        ours, theirs = got["generated_ids"], ref_gen[k]
        n = min(len(ours), len(theirs))
        same = 0
        while same < n and ours[same] == theirs[same]:
            same += 1
        # tinyllm stops at EOS; the reference was told not to. Compare up to there.
        gen_report[k] = {"compared": n, "identical_prefix": same, "text": tok.decode(ours)}
        if same < n:
            failures.append(f"greedy generation '{k}' diverges at token {same} of {n}")
    report["checks"]["greedy_generation"] = gen_report

    # 6. llama.cpp on the same prompts, if available.
    if args.llama_cpp:
        root = Path(args.llama_cpp)
        bindir = root / "build" / "bin"
        conv = [sys.executable, str(Path(__file__).parent / "convert_gguf.py"), "--llama-cpp", str(root)]
        if args.assume_pre:
            conv += ["--assume-pre", args.assume_pre]
        ggufs = {}
        for fmt in ("f32", "q8_0"):
            ggufs[fmt] = work / f"model-{fmt}.gguf"
            run(conv + ["--", args.model, "--outtype", fmt, "--outfile", str(ggufs[fmt])])
        ggufs["q4_0"] = work / "model-q4_0.gguf"
        run([str(bindir / "llama-quantize"), "--pure", str(ggufs["f32"]), str(ggufs["q4_0"]), "q4_0"])
        for fmt, path in ggufs.items():
            per = []
            for k, ids in prompt_ids.items():
                out = work / f"llama-{fmt}-{k}.npy"
                run([str(bindir / "llama_logits"), str(path), ",".join(map(str, ids)), str(out),
                     str(args.threads or os.cpu_count())])
                per.append(compare(ref_logits[k], np.load(out)))
            logits_report[f"llama.cpp {fmt}"] = agg = aggregate(per)
            ours = logits_report[f"tinyllm {fmt}"]["kl_mean"]
            if fmt != "f32" and ours > KL_VS_LLAMA_CPP * agg["kl_mean"] + 1e-4:
                failures.append(f"{fmt}: mean KL {ours:.3g} vs llama.cpp {agg['kl_mean']:.3g}")
    report["checks"]["logits_vs_pytorch"] = logits_report
    report["failures"] = failures

    (out_dir / "verify.json").write_text(json.dumps(report, indent=2))
    lines = [
        f"Reference: Hugging Face transformers (PyTorch, float32), {len(PROMPTS)} prompts, "
        f"{logits_report['tinyllm f32']['positions']} token positions.",
        "",
        "| engine / weights | max abs logit diff | top-1 agreement | mean KL (nats) |",
        "|---|---|---|---|",
    ]
    for name, m in logits_report.items():
        lines.append(f"| {name} | {m['max_abs_diff']:.2e} | {100 * m['top1_agreement']:.1f}% | {m['kl_mean']:.2e} |")
    tk = report["checks"]["tokenizer"]
    lines += [
        "",
        f"- Tokenizer: {tk.get('strings', '?')} strings encoded and {tk.get('decoded_sequences', '?')} sequences "
        f"decoded; mismatches: {sum(v for kk, v in tk.items() if 'mismatch' in kk) if tk else '?'}.",
        f"- KV cache: batched vs token-by-token logits, max abs diff {kv['max_abs_diff']:.1e}.",
        "- Greedy generation (f32): "
        + ", ".join(f"{k} {g['identical_prefix']}/{g['compared']}" for k, g in gen_report.items())
        + " tokens identical to transformers.",
    ]
    (out_dir / "verify.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if failures:
        print("\nFAILED:\n  " + "\n  ".join(failures), file=sys.stderr)
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()

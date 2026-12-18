#!/usr/bin/env python3
"""Benchmark tinyllm against llama.cpp on the same model and machine.

Both engines run the same tests as `llama-bench`: `ppN` processes an N-token
prompt in one batch, `tgN` generates N tokens one at a time from an empty
context. Results are tokens per second, mean ± standard deviation over the
repetitions. A second table shows what each tinyllm kernel set contributes.

Speed does not depend on weight values, so the synthetic model from
`make_test_model.py` gives the same numbers as the real checkpoint.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

FORMATS = ("f32", "q8_0", "q4_0")


def sh(cmd, env=None):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, env=env).stdout


def cpu_info():
    info = {"machine": platform.machine(), "logical_cpus": os.cpu_count()}
    try:
        for line in sh(["lscpu"]).splitlines():
            key, _, val = line.partition(":")
            if key.strip() in ("Model name", "Thread(s) per core", "Core(s) per socket", "L2 cache", "L3 cache"):
                info[key.strip()] = val.strip()
    except (OSError, subprocess.CalledProcessError):
        info["Model name"] = platform.processor()
    return info


def tinyllm(binary, model, fmt, threads, pp, tg, reps, kernels=None):
    env = dict(os.environ)
    if kernels:
        env["TINYLLM_KERNELS"] = kernels
    out = sh([binary, "bench", "--model", model, "--weights", fmt, "--threads", str(threads),
              "-p", str(pp), "-n", str(tg), "-r", str(reps), "--json"], env=env)
    return json.loads(out.strip().splitlines()[-1])


def llama_bench(bindir, gguf, threads, pp, tg, reps):
    out = sh([str(bindir / "llama-bench"), "-m", str(gguf), "-t", str(threads), "-p", str(pp), "-n", str(tg),
              "-r", str(reps), "-o", "json"])
    res = {}
    for row in json.loads(out):
        key = "pp" if row["n_prompt"] > 0 else "tg"
        res[key] = (row["avg_ts"], row["stddev_ts"])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face model directory")
    ap.add_argument("--binary", default="target/release/tinyllm")
    ap.add_argument("--llama-cpp", help="llama.cpp checkout built by scripts/setup_llama_cpp.sh")
    ap.add_argument("--assume-pre", help="passed to convert_gguf.py for synthetic test tokenizers")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--pp", type=int, default=512)
    ap.add_argument("--tg", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="results/bench")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    for fmt in FORMATS:
        r = tinyllm(args.binary, args.model, fmt, args.threads, args.pp, args.tg, args.reps)
        rows[("tinyllm", fmt)] = {"pp": (r["pp_tok_per_s"], r["pp_sd"]), "tg": (r["tg_tok_per_s"], r["tg_sd"]),
                                  "kernels": r["kernels"], "mb": r["model_bytes"] / 1e6}
        print(f"tinyllm {fmt}: {rows[('tinyllm', fmt)]}", file=sys.stderr)

    llama_commit = None
    if args.llama_cpp:
        root = Path(args.llama_cpp)
        bindir = root / "build" / "bin"
        llama_commit = sh(["git", "-C", str(root), "rev-parse", "HEAD"]).strip()
        work = Path(tempfile.mkdtemp(prefix="tinyllm-bench-"))
        conv = [sys.executable, str(Path(__file__).parent / "convert_gguf.py"), "--llama-cpp", str(root)]
        if args.assume_pre:
            conv += ["--assume-pre", args.assume_pre]
        ggufs = {}
        for fmt in ("f32", "q8_0"):
            ggufs[fmt] = work / f"model-{fmt}.gguf"
            sh(conv + ["--", args.model, "--outtype", fmt, "--outfile", str(ggufs[fmt])])
        ggufs["q4_0"] = work / "model-q4_0.gguf"
        sh([str(bindir / "llama-quantize"), "--pure", str(ggufs["f32"]), str(ggufs["q4_0"]), "q4_0"])
        for fmt in FORMATS:
            r = llama_bench(bindir, ggufs[fmt], args.threads, args.pp, args.tg, args.reps)
            rows[("llama.cpp", fmt)] = {**r, "mb": ggufs[fmt].stat().st_size / 1e6}
            print(f"llama.cpp {fmt}: {r}", file=sys.stderr)

    # Kernel ablation: same engine, each instruction set.
    available = [k for k in ("scalar", "avx2", "avx512vnni", "neon")]
    ablation = {}
    for k in available:
        try:
            r = tinyllm(args.binary, args.model, "q8_0", args.threads, 128, 32, max(2, args.reps // 2), kernels=k)
        except subprocess.CalledProcessError:
            continue  # not supported on this CPU
        ablation[k] = {"pp": (r["pp_tok_per_s"], r["pp_sd"]), "tg": (r["tg_tok_per_s"], r["tg_sd"])}
        print(f"kernels {k}: {ablation[k]}", file=sys.stderr)

    cpu = cpu_info()
    fmt_ts = lambda v: f"{v[0]:.1f} ± {v[1]:.1f}"  # noqa: E731
    lines = [
        f"Machine: {cpu.get('Model name', '?')}, {args.threads} threads "
        f"({cpu.get('Core(s) per socket', '?')} cores per socket, {cpu.get('Thread(s) per core', '?')} thread(s) "
        f"per core), {date.today().isoformat()}.",
        f"Model: `{args.model}`. Tokens per second, mean ± sd of {args.reps} runs.",
        "",
        f"| engine | weights | size (MB) | pp{args.pp} | tg{args.tg} |",
        "|---|---|---|---|---|",
    ]
    for fmt in FORMATS:
        for eng in ("tinyllm", "llama.cpp"):
            if (eng, fmt) in rows:
                r = rows[(eng, fmt)]
                lines.append(f"| {eng} | {fmt} | {r['mb']:.0f} | {fmt_ts(r['pp'])} | {fmt_ts(r['tg'])} |")
    if ablation:
        lines += ["", "tinyllm q8_0 by kernel set (pp128 / tg32):", "",
                  "| kernels | pp128 | tg32 |", "|---|---|---|"]
        for k, r in ablation.items():
            lines.append(f"| {k} | {fmt_ts(r['pp'])} | {fmt_ts(r['tg'])} |")
    if llama_commit:
        lines += ["", f"llama.cpp commit `{llama_commit[:12]}`, built with `GGML_NATIVE=ON`; q4_0 made with "
                      "`llama-quantize --pure` so every tensor uses the same format as tinyllm."]

    (out_dir / "bench.md").write_text("\n".join(lines) + "\n")
    (out_dir / "bench.json").write_text(json.dumps({
        "cpu": cpu, "threads": args.threads, "llama_cpp_commit": llama_commit,
        "rows": [{"engine": e, "weights": f, **v} for (e, f), v in rows.items()],
        "kernel_ablation": ablation,
    }, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

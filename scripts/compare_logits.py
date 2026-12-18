#!/usr/bin/env python3
"""Compare two logit arrays (reference vs candidate), position by position.

Reports the error in logit units and, more meaningfully, in probability space:
top-1 agreement and the KL divergence of the candidate's next-token
distribution from the reference's. Exits non-zero if a threshold is exceeded.
"""

import argparse
import json
import sys

import numpy as np


def log_softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def compare(ref, got):
    ref = ref.astype(np.float64)
    got = got.astype(np.float64)
    diff = np.abs(ref - got)
    lp_ref, lp_got = log_softmax(ref), log_softmax(got)
    kl = (np.exp(lp_ref) * (lp_ref - lp_got)).sum(axis=-1)
    top1 = ref.argmax(-1) == got.argmax(-1)
    # Top-5 sets equal, ignoring order.
    top5 = [set(a) == set(b) for a, b in zip(np.argsort(-ref)[:, :5], np.argsort(-got)[:, :5])]
    return {
        "positions": int(ref.shape[0]),
        "vocab": int(ref.shape[1]),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "logit_std": float(ref.std()),
        "rel_rms_error": float(np.sqrt((diff**2).mean()) / ref.std()),
        "top1_agreement": float(np.mean(top1)),
        "top5_set_agreement": float(np.mean(top5)),
        "kl_mean": float(kl.mean()),
        "kl_max": float(kl.max()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--label", default="")
    ap.add_argument("--max-abs", type=float, help="fail if max |diff| exceeds this")
    ap.add_argument("--max-kl", type=float, help="fail if mean KL exceeds this")
    ap.add_argument("--min-top1", type=float, help="fail if top-1 agreement is below this")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    ref, got = np.load(args.reference), np.load(args.candidate)
    if ref.shape != got.shape:
        sys.exit(f"shape mismatch: {ref.shape} vs {got.shape}")
    r = compare(ref, got)
    r["label"] = args.label

    failures = []
    if args.max_abs is not None and r["max_abs_diff"] > args.max_abs:
        failures.append(f"max_abs_diff {r['max_abs_diff']:.3g} > {args.max_abs}")
    if args.max_kl is not None and r["kl_mean"] > args.max_kl:
        failures.append(f"kl_mean {r['kl_mean']:.3g} > {args.max_kl}")
    if args.min_top1 is not None and r["top1_agreement"] < args.min_top1:
        failures.append(f"top1_agreement {r['top1_agreement']:.3f} < {args.min_top1}")
    r["pass"] = not failures

    if args.json:
        print(json.dumps(r))
    else:
        print(
            f"{args.label:>14}  positions={r['positions']}  max|Δ|={r['max_abs_diff']:.2e}  "
            f"relRMS={r['rel_rms_error']:.2e}  top1={r['top1_agreement']:.3f}  "
            f"top5={r['top5_set_agreement']:.3f}  KL mean={r['kl_mean']:.2e} max={r['kl_max']:.2e}"
        )
    for f in failures:
        print(f"FAIL ({args.label}): {f}", file=sys.stderr)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

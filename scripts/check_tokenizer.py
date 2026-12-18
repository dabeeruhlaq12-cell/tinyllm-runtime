#!/usr/bin/env python3
"""Differential test: tinyllm's tokenizer against Hugging Face `tokenizers`.

Encodes a corpus of hand-picked edge cases, seeded random Unicode strings and
real text with both implementations and reports every disagreement. Also
checks that decoding returns the same text as the reference decoder.
"""

import argparse
import glob
import json
import os
import random
import subprocess
import sys

from tokenizers import Tokenizer

EDGE_CASES = [
    "",
    " ",
    "  ",
    "\n",
    "\n\n",
    "Hello world",
    " Hello world",
    "Hello  world",
    "Hello   world  ",
    "it's we're they've I'm you'll he'd IT'S",
    "don't won't can't o'clock ''quoted''",
    "123 4567 89.01 1,000,000 3.14159",
    "a1b2c3 x99y",
    "tabs\tand\ttabs\t\tdouble",
    "carriage\r\nreturn",
    "non\u00a0breaking\u2003em\u3000ideographic spaces",
    "naïve café résumé Ångström",
    "e\u0301 (combining accent) vs é",
    "日本語のテキストと中文文本",
    "한국어 텍스트",
    "Русский текст, Ελληνικά, עברית, العربية",
    "हिंदी पाठ और देवनागरी",
    "emoji 🙂👍🏽👨‍👩‍👧 flags 🇮🇳",
    "math ∑ x² ≤ ∞ and ½ ⅓ ¼ Ⅻ",
    "code: fn main() { println!(\"{}\", x + 1); } // done",
    "<|endoftext|>",
    "before<|endoftext|>after",
    "<|im_start|>user\nhi<|im_end|>",
    "<|im_start|><|im_end|> back to back",
    "<|endoftext",
    "\u0000\u0001 control \u007f chars",
    "trailing space ",
    "  leading spaces",
    "!!!??? ... --- ___",
    "A" * 300,
    "word " * 50,
]


def random_strings(n, seed):
    rng = random.Random(seed)
    pools = [
        "abcxyz ABC  ",
        "0123456789",
        " \t\n\r\u00a0\u2009\u3000",
        "'\"!?.,;:-_()[]{}<>@#$%^&*+=/\\|~`",
        "éüñçßøåæœ",
        "日本語中文한국",
        "αβγδЖЩЯ",
        "👍🙂🏽‍",
        "٠١٢३४५①②⅓",
        "\u0301\u0308\u200d\u200b",
    ]
    out = []
    for _ in range(n):
        length = rng.randint(1, 40)
        s = "".join(rng.choice(rng.choice(pools)) for _ in range(length))
        out.append(s)
    return out


def real_text(limit):
    out = []
    for path in sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))[-40:]:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                out.append(line.rstrip("\n"))
                if len(out) >= limit:
                    return out
    return out


def run_tinyllm(binary, model, texts, add_special):
    cmd = [binary, "tokenize", "--model", model]
    if add_special:
        cmd.append("--add-special-tokens")
    stdin = "".join(json.dumps(t) + "\n" for t in texts)
    res = subprocess.run(cmd, input=stdin, capture_output=True, text=True, check=True)
    return [json.loads(line) for line in res.stdout.splitlines()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--binary", default="target/release/tinyllm")
    ap.add_argument("--random", type=int, default=3000, help="number of random strings")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--json", help="write a summary here")
    args = ap.parse_args()

    ref = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    texts = EDGE_CASES + random_strings(args.random, args.seed) + real_text(2000)

    summary = {"strings": len(texts)}
    failures = 0
    for add_special in (False, True):
        got = run_tinyllm(args.binary, args.model, texts, add_special)
        mism = []
        for t, g in zip(texts, got):
            want = ref.encode(t, add_special_tokens=add_special).ids
            if g != want:
                mism.append((t, want, g))
        summary[f"encode_mismatches_add_special={add_special}"] = len(mism)
        failures += len(mism)
        for t, want, g in mism[:5]:
            print(f"MISMATCH (add_special={add_special}) {t!r}\n  ref: {want}\n  got: {g}", file=sys.stderr)

    # Decoding: the reference ids for every string, plus a few id sequences
    # that split multi-byte characters, decoded by both implementations.
    id_lists = [ref.encode(t, add_special_tokens=True).ids for t in texts]
    id_lists += [ids[1:] for ids in id_lists if len(ids) > 2]
    for skip in (False, True):
        cmd = [args.binary, "detokenize", "--model", args.model] + (["--skip-special-tokens"] if skip else [])
        stdin = "".join(json.dumps(ids) + "\n" for ids in id_lists)
        res = subprocess.run(cmd, input=stdin, capture_output=True, text=True, check=True)
        got = [json.loads(line) for line in res.stdout.splitlines()]
        mism = [(ids, ref.decode(ids, skip_special_tokens=skip), g)
                for ids, g in zip(id_lists, got) if g != ref.decode(ids, skip_special_tokens=skip)]
        summary[f"decode_mismatches_skip_special={skip}"] = len(mism)
        failures += len(mism)
        for ids, want, g in mism[:5]:
            print(f"DECODE MISMATCH (skip={skip}) {ids}\n  ref: {want!r}\n  got: {g!r}", file=sys.stderr)
    summary["decoded_sequences"] = len(id_lists)

    print(json.dumps(summary, indent=2))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=2)
    if failures:
        print(f"FAIL: {failures} tokenization mismatches", file=sys.stderr)
        sys.exit(1)
    print(f"OK: {len(texts)} strings encoded and {len(id_lists)} sequences decoded identically to Hugging Face tokenizers")


if __name__ == "__main__":
    main()

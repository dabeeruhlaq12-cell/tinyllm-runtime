#!/usr/bin/env python3
"""Run llama.cpp's own `convert_hf_to_gguf.py`, optionally overriding its
tokenizer detection.

llama.cpp identifies a tokenizer's pre-tokenizer by hashing its output on a
fixed text, and refuses tokenizers it does not know. The synthetic tokenizer
from `make_test_model.py` is not in its list, but it uses the same
pre-tokenizer as SmolLM2, so `--assume-pre smollm` tells the converter so.
The real SmolLM2 checkpoint needs no override.

Example:
  scripts/convert_gguf.py --llama-cpp vendor/llama.cpp -- models/SmolLM2-135M \\
      --outtype f32 --outfile models/smollm2-f32.gguf
"""

import argparse
import runpy
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llama-cpp", required=True, type=Path, help="llama.cpp checkout")
    ap.add_argument("--assume-pre", help="pre-tokenizer name to use instead of detecting it")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="arguments for convert_hf_to_gguf.py, after --")
    args = ap.parse_args()
    rest = args.rest[1:] if args.rest[:1] == ["--"] else args.rest

    root = args.llama_cpp.resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(1, str(root / "gguf-py"))
    if args.assume_pre:
        import conversion.base as base

        base.TextModel.get_vocab_base_pre = lambda self, tokenizer: args.assume_pre

    script = root / "convert_hf_to_gguf.py"
    sys.argv = [str(script), *rest]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()

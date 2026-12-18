#!/usr/bin/env python3
"""Create a randomly initialised Llama model and a byte-level BPE tokenizer.

The model has exactly the shape of SmolLM2-135M (or a tiny shape for fast
tests), so it exercises the same code paths and runs at the same speed as the
real checkpoint, without needing a network download. Weights are saved in
bfloat16, like the published checkpoint.

The tokenizer is trained with Hugging Face `tokenizers` on local text and uses
the same pre-tokenizer pipeline as SmolLM2 (Digits, then ByteLevel).
"""

import argparse
import glob
import json
import os
import sys

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import LlamaConfig, LlamaForCausalLM

SHAPES = {
    # Architecture of HuggingFaceTB/SmolLM2-135M.
    "smollm2-135m": dict(
        hidden_size=576,
        intermediate_size=1536,
        num_hidden_layers=30,
        num_attention_heads=9,
        num_key_value_heads=3,
        vocab_size=49152,
        max_position_embeddings=8192,
        rope_theta=100000.0,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
        initializer_range=0.041666666666666664,
    ),
    # Small enough for unit tests; still uses grouped-query attention.
    "tiny": dict(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=4096,
        max_position_embeddings=512,
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
        initializer_range=0.08,
    ),
}


def training_text():
    """Plain text that ships with every Python install: the stdlib sources."""
    files = sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))
    for path in files[:300]:
        with open(path, encoding="utf-8", errors="replace") as f:
            yield f.read()


def build_tokenizer(vocab_size):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)]
    )
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(training_text(), trainer=trainer)
    return tok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shape", choices=sorted(SHAPES), default="smollm2-135m")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer-vocab", type=int, default=4096)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = LlamaConfig(**SHAPES[args.shape], bos_token_id=0, eos_token_id=0)
    model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    model.save_pretrained(args.out, safe_serialization=True)

    tok = build_tokenizer(min(args.tokenizer_vocab, cfg.vocab_size))
    tok.save(os.path.join(args.out, "tokenizer.json"))

    with open(os.path.join(args.out, "README.txt"), "w") as f:
        f.write(f"Random {args.shape} model made by scripts/make_test_model.py (seed {args.seed}).\n"
                "Not a trained model: use it for correctness and speed checks only.\n")
    n_params = sum(p.numel() for p in model.parameters())
    print(json.dumps({"out": args.out, "shape": args.shape, "parameters": n_params}), file=sys.stderr)


if __name__ == "__main__":
    main()

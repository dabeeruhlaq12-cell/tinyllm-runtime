#!/usr/bin/env python3
"""Reference outputs from Hugging Face `transformers` (PyTorch, float32).

Writes the logits for every position of a prompt to a .npy file, and
optionally the ids of a greedy continuation, for comparison with tinyllm.
"""

import argparse
import json
import sys

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", help="text, tokenized with the model's tokenizer.json")
    ap.add_argument("--ids", help="comma-separated token ids (overrides --prompt)")
    ap.add_argument("--out", required=True, help="where to write the logits (.npy)")
    ap.add_argument("--generate", type=int, default=0, help="greedy tokens to generate")
    ap.add_argument("--generate-out", help="where to write generated ids (.json)")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    if args.ids:
        ids = [int(x) for x in args.ids.split(",")]
    elif args.prompt is not None:
        ids = Tokenizer.from_file(f"{args.model}/tokenizer.json").encode(args.prompt).ids
    else:
        sys.exit("give --prompt or --ids")

    model = LlamaForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    x = torch.tensor([ids])
    with torch.inference_mode():
        logits = model(x).logits[0].float().numpy()
    np.save(args.out, logits.astype(np.float32))
    print(f"wrote {logits.shape} logits to {args.out}", file=sys.stderr)

    if args.generate:
        with torch.inference_mode():
            out = model.generate(
                x,
                attention_mask=torch.ones_like(x),
                max_new_tokens=args.generate,
                do_sample=False,
                eos_token_id=None,
                pad_token_id=0,
            )
        gen = out[0, len(ids):].tolist()
        with open(args.generate_out, "w") as f:
            json.dump({"prompt_ids": ids, "generated_ids": gen}, f)
        print(f"wrote {len(gen)} generated ids to {args.generate_out}", file=sys.stderr)


if __name__ == "__main__":
    main()

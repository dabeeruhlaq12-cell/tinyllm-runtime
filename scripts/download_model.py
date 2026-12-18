#!/usr/bin/env python3
"""Download SmolLM2-135M (or another Llama-family checkpoint) from Hugging Face.

Only the files tinyllm needs are fetched: config, tokenizer and safetensors
weights. The revision is pinned so results can be reproduced; the resolved
commit is printed. SmolLM2 is released by Hugging Face under Apache 2.0, and
its licence travels with the weights, not with this repository.
"""

import argparse
import json

from huggingface_hub import HfApi, snapshot_download

DEFAULT_REPO = "HuggingFaceTB/SmolLM2-135M"
# Pinned commit of the model repository. Override with --revision.
DEFAULT_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--out", default="models/SmolLM2-135M")
    args = ap.parse_args()

    info = HfApi().model_info(args.repo, revision=args.revision)
    path = snapshot_download(
        repo_id=args.repo,
        revision=info.sha,
        local_dir=args.out,
        allow_patterns=["config.json", "generation_config.json", "tokenizer.json", "*.safetensors",
                        "model.safetensors.index.json", "LICENSE*", "README.md"],
    )
    license_tag = next((t for t in (info.tags or []) if t.startswith("license:")), "license: unknown")
    print(json.dumps({"repo": args.repo, "revision": info.sha, "path": path, "license": license_tag}))


if __name__ == "__main__":
    main()

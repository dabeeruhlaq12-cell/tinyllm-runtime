# tinyllm-runtime

[![CI](https://github.com/dabeeruhlaq12-cell/tinyllm-runtime/actions/workflows/ci.yml/badge.svg)](https://github.com/dabeeruhlaq12-cell/tinyllm-runtime/actions/workflows/ci.yml)

A small transformer inference engine for Llama-family language models, written from scratch in Rust: tokenizer, weight loading, attention with a KV cache, Q8_0/Q4_0 quantisation, AVX2, AVX-512 VNNI and NEON kernels, and a thread pool built for the decode loop.

It runs [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) on a CPU, and every number it produces is checked against Hugging Face `transformers` (PyTorch) and llama.cpp in CI.

**This is not a replacement for llama.cpp.** It is a readable, tested implementation of what happens beneath an LLM API, about 3,800 lines with no ML dependencies, and an honest measurement of how close a from-scratch engine gets to a mature one.

```console
$ tinyllm generate -m models/SmolLM2-135M -w q8_0 -n 48 -p "Once upon a time, in a small village by the sea,"
Once upon a time, in a small village by the sea, lived a kind-hearted farmer named Mr. Thompson. He had a
beautiful garden filled with colorful flowers and delicious fruits. One day, he decided to plant a new
garden in his backyard.
```

## Results

All results below are for SmolLM2-135M (revision `93efa2f`), from the [reference CI job](.github/workflows/ci.yml) unless noted. The full tables are in [docs/results.md](docs/results.md).

### Correctness

Reference: `transformers` 5.27.1, PyTorch 2.16 in float32 with eager attention, on 4 prompts (prose, code, Q&A, numbers), 156 token positions.

| engine / weights | max abs logit diff | top-1 agreement | mean KL vs reference (nats) |
|---|---|---|---|
| **tinyllm f32** | **2.1e-04** | **100.0%** | **2.4e-11** |
| llama.cpp f32 | 1.5e-02 | 100.0% | 1.4e-07 |
| **tinyllm q8_0** | 15.4 | 93.2% | **0.0462** |
| llama.cpp q8_0 | 15.6 | 94.5% | 0.0456 |
| **tinyllm q4_0** | 22.2 | 72.6% | **0.487** |
| llama.cpp q4_0 | 22.3 | 74.2% | 0.483 |

- **f32 matches PyTorch to float32 rounding**: greedy generation produces the same 48 tokens as `transformers` on all four prompts. (llama.cpp's f32 differs more, largely because its KV cache is f16 by default.)
- **Quantised accuracy matches llama.cpp's for the same format.** The formats follow llama.cpp's block layouts, so the error, measured as KL divergence from the f32 reference, should be the same, and it is (within 1.5%). The large max logit differences are in both engines; they come from a few positions with very large logits.
- **Tokenizer**: 5,036 strings (edge cases, seeded random Unicode, real text) encode to exactly the same ids as Hugging Face `tokenizers`, and 9,470 id sequences decode to the same text.
- **KV cache**: processing a prompt as one batch and one token at a time through the cache gives bit-identical logits.

### Speed

4 threads, tokens per second, mean ± sd. `pp512` processes a 512-token prompt; `tg128` generates 128 tokens. Same tests as `llama-bench`, against llama.cpp at commit `b8cf501` built with `GGML_NATIVE=ON`.

| weights | tinyllm pp512 | llama.cpp pp512 | tinyllm tg128 | llama.cpp tg128 |
|---|---|---|---|---|
| f32 | 373 ± 8 | 620 ± 13 | **54.3 ± 0.9** | 53.9 ± 0.8 |
| q8_0 | 440 ± 4 | 709 ± 13 | 122.8 ± 0.9 | 185.3 ± 0.5 |
| q4_0 | 347 ± 3 | 917 ± 12 | 149.0 ± 2.7 | 292.9 ± 6.9 |

*GitHub-hosted runner, AMD EPYC 9V74 (2 cores, 2 threads each). Shared runners are noisy; treat these as indicative. [docs/results.md](docs/results.md) also has runs on an Intel Xeon with AVX-512.*

In short: f32 generation is level with llama.cpp (on both machines tested, within run-to-run noise); quantised generation runs at 50–65% of llama.cpp's speed on this runner. Prompt processing is the weakest part: 38–62% of llama.cpp here, and 15–50% on an AVX-512 Xeon, where llama.cpp's repacked VNNI matrix kernels pull further ahead. [Where the gap comes from](#where-the-gap-to-llamacpp-comes-from) explains why.

What the SIMD kernels contribute (q8_0, same machine):

| kernels | pp128 | tg32 |
|---|---|---|
| scalar (portable Rust) | 49.5 | 36.8 |
| AVX2 + FMA | 506.7 | 127.7 |
| AVX-512 VNNI | 546.7 | 129.4 |

## Quick start

You need Rust (the pinned toolchain installs itself through `rustup`). Python is only needed for downloading the model and for the verification scripts.

```bash
git clone https://github.com/dabeeruhlaq12-cell/tinyllm-runtime
cd tinyllm-runtime
cargo build --release

# Download SmolLM2-135M (Apache 2.0) from Hugging Face, about 270 MB.
pip install huggingface_hub==2.8.0
python scripts/download_model.py --out models/SmolLM2-135M

# Generate. Weights can be f32, q8_0 or q4_0 (quantised at load time).
target/release/tinyllm generate -m models/SmolLM2-135M -w q8_0 -p "The meaning of life is" -n 64
target/release/tinyllm generate -m models/SmolLM2-135M -w q4_0 -p "def quicksort(xs):" \
    --temperature 0.8 --top-p 0.95 --seed 1

# Benchmark, llama-bench style.
target/release/tinyllm bench -m models/SmolLM2-135M -w q8_0 -p 512 -n 128

# See where the time goes.
TINYLLM_PROFILE=1 target/release/tinyllm bench -m models/SmolLM2-135M -w q8_0 -p 0 -n 64
```

Other commands: `tokenize` and `detokenize` (JSON lines on stdin and stdout), `logits` (writes every position's logits to a `.npy` file), and `info`. Run `tinyllm help <command>` for options.

It also works as a library:

```rust
use tinyllm::{Logits, Model, Tokenizer, WeightFormat};

let dir = std::path::Path::new("models/SmolLM2-135M");
let model = Model::load(dir, WeightFormat::Q8_0)?;
let tok = Tokenizer::from_file(&dir.join("tokenizer.json"))?;
let mut cache = model.new_cache(256);
let logits = model.forward(&tok.encode("The capital of France is", false)?, &mut cache, Logits::Last)?;
```

## How it works

```
text ─► tokenizer ─► ids ─► embedding ─► 30 × [ RMSNorm ─► QKV ─► RoPE ─► attention (KV cache) ─► out-proj ─► +
                                                 RMSNorm ─► gate/up ─► SiLU·mul ─► down ─► + ] ─► RMSNorm ─► LM head ─► sampler
```

| file | what it does |
|---|---|
| [`src/tokenizer/`](src/tokenizer/) | Byte-level BPE from a Hugging Face `tokenizer.json`: added/special tokens (leftmost-longest), the `Digits` and `ByteLevel` pre-tokenizers, GPT-2 byte mapping, rank-ordered merges with a word cache. The GPT-2 split regex uses a look-ahead that Rust's `regex` crate lacks, so it is a hand-written scanner. Unsupported configurations are rejected at load time rather than silently mis-tokenised. |
| [`src/safetensors.rs`](src/safetensors.rs) | Reads single or sharded safetensors files, with bounds checks, converting F32/F16/BF16 to f32 (including f16 subnormals). |
| [`src/model.rs`](src/model.rs) | The Llama forward pass: grouped-query attention, rotary embeddings in Hugging Face's "rotate half" layout, SwiGLU. Q/K/V are stacked into one matrix and gate/up into another, so each runs as one parallel loop over one quantised input. The KV cache is head-major (`[kv_head][position][head_dim]`) so the keys a query reads are contiguous. |
| [`src/linear.rs`](src/linear.rs) | Weight matrices in f32, Q8_0 or Q4_0, and the parallel matrix multiply. Work is split by row; each group of four rows stays in L1 while it is applied to every token of a batch. |
| [`src/kernels/`](src/kernels/) | Dot products and quantisation: scalar reference, AVX2 + FMA, AVX-512 VNNI, NEON. Selected at run time; `TINYLLM_KERNELS=scalar\|avx2\|avx512vnni\|neon` forces one. |
| [`src/threadpool.rs`](src/threadpool.rs) | A pool whose idle workers spin briefly before sleeping. One token runs about 150 parallel loops of a few to tens of microseconds each, and waking sleeping threads for each one was the largest cost in early versions. Tasks are handed out from an atomic counter. |
| [`src/sampler.rs`](src/sampler.rs), [`src/generate.rs`](src/generate.rs) | Greedy, temperature, top-k and top-p sampling with a seeded generator; batched prefill then token-by-token decoding with UTF-8-safe streaming. |
| [`src/profile.rs`](src/profile.rs) | Per-operation timing behind `TINYLLM_PROFILE=1`. |

### Quantisation

Both formats use llama.cpp's block layouts, so quality can be compared like for like:

- **Q8_0**: blocks of 32 weights sharing one scale, `w ≈ d · q` with `q ∈ [−127, 127]`. 9 bits per weight here (llama.cpp: 8.5) because scales are stored as f32 rather than f16.
- **Q4_0**: blocks of 32, `w ≈ d · (q − 8)` with `q ∈ [0, 15]`, two weights per byte. The scale maps the largest-magnitude weight to −8 exactly. 5 bits per weight here (llama.cpp: 4.5) because scales are stored as f32 rather than f16.

Quantised matrix-vector products also quantise the activation vector to Q8_0, so the inner loop is an integer dot product. Integer multiply instructions need one unsigned operand, so the shared input is made non-negative (`|x|`) once per block and its sign is moved onto each weight row; AVX2 then uses `vpmaddubsw` + `vpmaddwd`, and AVX-512 VNNI does it in one `vpdpbusd`. The embedding table is quantised too and dequantised one row at a time on lookup, as llama.cpp does.

## How it is verified

Correctness is checked by independent implementations, never by the engine against itself:

1. **Unit tests** (`cargo test`, 25 tests): every SIMD kernel against the scalar one on every kernel set the CPU supports, quantisation error bounds, f16 conversion edge cases, the GPT-2 splitter, sampling determinism, thread pool behaviour. CI runs them on x86-64 Linux, AArch64 Linux (the NEON kernels) and Apple silicon, once with the best kernels and once with scalar ones.
2. **Tokenizer** ([`scripts/check_tokenizer.py`](scripts/check_tokenizer.py)): differential test against Hugging Face `tokenizers`, encoding and decoding.
3. **Logits** ([`scripts/verify.py`](scripts/verify.py)): every position's logits against `transformers`, in all three weight formats, plus batched-vs-incremental KV cache equality and token-by-token greedy generation.
4. **Against llama.cpp**: the same prompts through llama.cpp's own converter and runtime (via [`tools/llama_logits.cpp`](tools/llama_logits.cpp)), so quantised accuracy is judged against a mature implementation of the same formats. CI fails if tinyllm's KL divergence exceeds llama.cpp's by more than 25%.

To run everything locally:

```bash
pip install -r scripts/requirements.txt
scripts/setup_llama_cpp.sh vendor/llama.cpp            # pinned commit, about 5 minutes
python scripts/verify.py --model models/SmolLM2-135M --llama-cpp vendor/llama.cpp
python scripts/bench.py  --model models/SmolLM2-135M --llama-cpp vendor/llama.cpp
```

No network? `scripts/make_test_model.py` builds a randomly initialised model with exactly SmolLM2-135M's shape and a tokenizer trained on local text. Speed does not depend on weight values, so benchmarks on it match the real model, and every correctness check runs on it too (add `--assume-pre smollm` for the llama.cpp converter).

## Where the gap to llama.cpp comes from

Measured with `TINYLLM_PROFILE=1` and by reading llama.cpp's CPU backend:

- **Prompt processing is a matrix-matrix product, and tinyllm treats it as many matrix-vector products.** Each group of four weight rows is reused across tokens from L1, but each token is still a separate pass, so the integer units wait on loads. llama.cpp uses register-tiled GEMM micro-kernels (several rows × several tokens per inner loop) and, for Q4_0/Q8_0, repacks weights at load time into interleaved layouts made for those kernels. This is the largest gap and the clearest next step.
- **Quantised decoding is limited by how weights stream from memory.** tinyllm stores quants and scales in separate arrays and each row as its own stream; llama.cpp's repacked layouts give one contiguous stream per group of rows and half-size f16 scales. The Q4_0 kernel also unpacks nibbles per row instead of using pre-shuffled weights.
- **Attention is computed directly** (scores, softmax, weighted sum) rather than in fused, tiled blocks, which matters more as contexts grow.
- f32 decoding, which is mostly memory bandwidth, is level or close, which suggests the thread pool and dispatch overheads are no longer the main bottleneck.

## Limitations

- Llama-architecture models only (SmolLM2, TinyLlama, Llama 2/3 style), with default RoPE. Models needing RoPE scaling, biases, sliding windows or other activations are rejected at load time.
- CPU only; one sequence at a time; no chat template handling.
- f32, Q8_0 and Q4_0 weights only; the KV cache is f32.
- Tokenizers: byte-level BPE (`tokenizer.json`) only; no SentencePiece models.
- Weights are converted at load time rather than memory-mapped, so loading takes about a second and memory holds one converted copy.
- The NEON kernels are tested in CI on AArch64 but have not been tuned on Apple hardware.

## Project layout

```
src/            engine (library + `tinyllm` CLI)
examples/       kernel_bench.rs: per-layer kernel timings
scripts/        model download, verification, benchmarks, synthetic test model
tools/          llama_logits.cpp: dumps llama.cpp logits for comparison
docs/           results.md: full result tables and how they were produced
```

## Licence

Dual-licensed under [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE), at your option. Model weights are not part of this repository; SmolLM2 is published by Hugging Face under Apache 2.0.

## Acknowledgements

The quantisation formats and benchmark methodology follow [llama.cpp](https://github.com/ggml-org/llama.cpp), which is also the speed and accuracy baseline. Reference outputs come from Hugging Face [`transformers`](https://github.com/huggingface/transformers) and [`tokenizers`](https://github.com/huggingface/tokenizers). Written with Claude (Anthropic) as a pair programmer.

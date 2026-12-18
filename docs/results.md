# Results

Two sets of measurements, both produced by the scripts in this repository:

1. **GitHub Actions, real model.** The `reference` job in [CI](../.github/workflows/ci.yml) downloads SmolLM2-135M at revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, builds llama.cpp at commit `b8cf501a3b19f7c474770e1af8dc87d58af4f9de`, and runs [`scripts/verify.py`](../scripts/verify.py) and [`scripts/bench.py`](../scripts/bench.py). Every run publishes these tables in its job summary, so the numbers here can be checked against any later run.
2. **Development VM, synthetic model.** A randomly initialised model with SmolLM2-135M's exact shape, made by [`scripts/make_test_model.py`](../scripts/make_test_model.py). Speed does not depend on weight values, so its timings apply to the real model.

Shared and virtual machines are noisy: on the development VM, the same benchmark run twice gave llama.cpp f32 generation at 90.6 and 77.9 tokens/s. Differences under about 15% should not be read as real.

## 1. GitHub Actions: SmolLM2-135M (18 December 2026)

### Correctness

Reference: Hugging Face `transformers` 5.27.1, PyTorch 2.16.0 (CPU), float32, eager attention. Four prompts (prose, code, Q&A, numbers), 156 token positions.

| engine / weights | max abs logit diff | top-1 agreement | mean KL (nats) |
|---|---|---|---|
| tinyllm f32 | 2.12e-04 | 100.0% | 2.37e-11 |
| tinyllm q8_0 | 1.54e+01 | 93.2% | 4.62e-02 |
| tinyllm q4_0 | 2.22e+01 | 72.6% | 4.87e-01 |
| llama.cpp f32 | 1.48e-02 | 100.0% | 1.42e-07 |
| llama.cpp q8_0 | 1.56e+01 | 94.5% | 4.56e-02 |
| llama.cpp q4_0 | 2.23e+01 | 74.2% | 4.83e-01 |

- Tokenizer: 5,036 strings encoded and 9,470 sequences decoded; 0 mismatches with Hugging Face `tokenizers` 0.23.3.
- KV cache: batched vs token-by-token logits, max abs diff 0.
- Greedy generation (f32): prose 48/48, code 48/48, Q&A 48/48, numbers 48/48 tokens identical to `transformers`.

Sample (q8_0, greedy, 48 tokens):

```
Once upon a time, in a small village by the sea, lived a kind-hearted farmer named Mr. Thompson. He had a
beautiful garden filled with colorful flowers and delicious fruits. One day, he decided to plant a new
garden in his backyard.
```

### Speed

AMD EPYC 9V74, 4 threads (2 cores × 2 hardware threads). Tokens per second, mean ± sd of 3 runs.

| engine | weights | size (MB) | pp512 | tg128 |
|---|---|---|---|---|
| tinyllm | f32 | 538 | 373.1 ± 8.4 | 54.3 ± 0.9 |
| llama.cpp | f32 | 540 | 619.5 ± 13.0 | 53.9 ± 0.8 |
| tinyllm | q8_0 | 151 | 440.3 ± 4.1 | 122.8 ± 0.9 |
| llama.cpp | q8_0 | 145 | 709.4 ± 12.9 | 185.3 ± 0.5 |
| tinyllm | q4_0 | 84 | 347.1 ± 3.3 | 149.0 ± 2.7 |
| llama.cpp | q4_0 | 78 | 917.1 ± 12.3 | 292.9 ± 6.9 |

tinyllm q8_0 by kernel set (pp128 / tg32):

| kernels | pp128 | tg32 |
|---|---|---|
| scalar | 49.5 ± 0.7 | 36.8 ± 0.7 |
| avx2 | 506.7 ± 4.8 | 127.7 ± 5.0 |
| avx512vnni | 546.7 ± 1.0 | 129.4 ± 2.2 |

## 2. Development VM: synthetic SmolLM2-135M-shaped model (18 December 2026)

Intel Xeon @ 2.30 GHz (KVM guest, AVX-512 with VNNI), 4 threads on 4 cores. Tokens per second, mean ± sd of 5 runs.

| engine | weights | size (MB) | pp512 | tg128 |
|---|---|---|---|---|
| tinyllm | f32 | 538 | 650.6 ± 37.7 | 90.9 ± 5.4 |
| llama.cpp | f32 | 539 | 1326.6 ± 29.7 | 77.9 ± 4.1 |
| tinyllm | q8_0 | 151 | 576.1 ± 36.8 | 139.0 ± 16.9 |
| llama.cpp | q8_0 | 144 | 2520.3 ± 36.1 | 255.2 ± 40.7 |
| tinyllm | q4_0 | 84 | 407.4 ± 9.0 | 209.8 ± 5.3 |
| llama.cpp | q4_0 | 77 | 2685.3 ± 19.9 | 501.3 ± 42.0 |

| kernels (q8_0) | pp128 | tg32 |
|---|---|---|
| scalar | 125.4 ± 0.1 | 50.6 ± 0.4 |
| avx2 | 685.7 ± 1.7 | 152.1 ± 5.9 |
| avx512vnni | 797.4 ± 15.6 | 153.9 ± 4.1 |

The correctness checks also pass on this model. With random weights, quantisation hurts much more (q4_0 top-1 agreement falls to about 6% in both engines), but tinyllm's KL divergence again matches llama.cpp's for each format: 2.57e-3 vs 2.58e-3 for q8_0, and 0.276 vs 0.277 for q4_0.

## Reproducing

```bash
pip install -r scripts/requirements.txt
scripts/setup_llama_cpp.sh vendor/llama.cpp
cargo build --release
python scripts/download_model.py --out models/SmolLM2-135M
python scripts/verify.py --model models/SmolLM2-135M --llama-cpp vendor/llama.cpp
python scripts/bench.py  --model models/SmolLM2-135M --llama-cpp vendor/llama.cpp --threads 4
```

Without network access to Hugging Face:

```bash
python scripts/make_test_model.py --out models/synthetic
python scripts/verify.py --model models/synthetic --llama-cpp vendor/llama.cpp --assume-pre smollm
python scripts/bench.py  --model models/synthetic --llama-cpp vendor/llama.cpp --assume-pre smollm
```

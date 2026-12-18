#!/usr/bin/env bash
# Builds the llama.cpp revision used for comparisons, plus tools/llama_logits.
# Usage: scripts/setup_llama_cpp.sh [DEST]   (default: vendor/llama.cpp)
set -euo pipefail

LLAMA_CPP_COMMIT="b8cf501a3b19f7c474770e1af8dc87d58af4f9de"
DEST="${1:-vendor/llama.cpp}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [ ! -d "$DEST/.git" ]; then
  git init -q "$DEST"
  git -C "$DEST" remote add origin https://github.com/ggml-org/llama.cpp.git
fi
git -C "$DEST" fetch -q --depth 1 origin "$LLAMA_CPP_COMMIT"
git -C "$DEST" checkout -q FETCH_HEAD

cmake -S "$DEST" -B "$DEST/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF >/dev/null
cmake --build "$DEST/build" -j"$(nproc)" --target llama-bench llama-quantize >/dev/null

g++ -O2 -std=c++17 "$ROOT/tools/llama_logits.cpp" \
  -I"$DEST/include" -I"$DEST/ggml/include" -L"$DEST/build/bin" \
  -lllama -lggml -lggml-base -Wl,-rpath,"$(cd "$DEST/build/bin" && pwd)" \
  -o "$DEST/build/bin/llama_logits"

echo "llama.cpp $LLAMA_CPP_COMMIT built in $DEST/build/bin"

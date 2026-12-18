// Dumps llama.cpp's logits for every position of a token sequence to a .npy
// file, so they can be compared with PyTorch and tinyllm on the same inputs.
//
// Build against a llama.cpp checkout (see scripts/setup_llama_cpp.sh):
//   g++ -O2 -std=c++17 tools/llama_logits.cpp -I$LLAMA/include -I$LLAMA/ggml/include \
//       -L$LLAMA/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build/bin -o llama_logits
//
// Usage: llama_logits MODEL.gguf IDS(comma-separated) OUT.npy [THREADS]

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

static void write_npy(const char *path, size_t rows, size_t cols, const std::vector<float> &data) {
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " +
                         std::to_string(cols) + "), }";
    size_t total = 10 + header.size() + 1;
    header.append((total + 63) / 64 * 64 - total, ' ');
    header.push_back('\n');
    FILE *f = std::fopen(path, "wb");
    if (!f) {
        std::perror(path);
        std::exit(1);
    }
    const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    std::fwrite(magic, 1, 8, f);
    unsigned short hlen = (unsigned short)header.size();
    std::fwrite(&hlen, 2, 1, f);
    std::fwrite(header.data(), 1, header.size(), f);
    std::fwrite(data.data(), sizeof(float), data.size(), f);
    std::fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s MODEL.gguf IDS OUT.npy [THREADS]\n", argv[0]);
        return 2;
    }
    std::vector<llama_token> ids;
    std::stringstream ss(argv[2]);
    for (std::string item; std::getline(ss, item, ',');) ids.push_back(std::stoi(item));
    int threads = argc > 4 ? std::atoi(argv[4]) : 4;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)ids.size() + 8;
    cp.n_batch = (uint32_t)ids.size();
    cp.n_ubatch = (uint32_t)ids.size();
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_batch batch = llama_batch_init((int32_t)ids.size(), 0, 1);
    for (size_t i = 0; i < ids.size(); i++) {
        batch.token[i] = ids[i];
        batch.pos[i] = (llama_pos)i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    batch.n_tokens = (int32_t)ids.size();
    if (llama_decode(ctx, batch) != 0) {
        std::fprintf(stderr, "llama_decode failed\n");
        return 1;
    }
    std::vector<float> out(ids.size() * (size_t)n_vocab);
    for (size_t i = 0; i < ids.size(); i++) {
        const float *row = llama_get_logits_ith(ctx, (int32_t)i);
        std::copy(row, row + n_vocab, out.begin() + i * n_vocab);
    }
    write_npy(argv[3], ids.size(), (size_t)n_vocab, out);
    std::fprintf(stderr, "wrote %zu x %d logits to %s\n", ids.size(), n_vocab, argv[3]);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

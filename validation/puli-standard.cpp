// Restore the rotated Puli checkpoint in chunks, then quantize for unmodified llama.cpp.
#include "llama.h"
#include "ggml-quants.h"
#include "gguf.h"
#include <dispatch/dispatch.h>
#include <sys/mman.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void require(bool ok, const char * msg) {
    if (!ok) {
        fprintf(stderr, "%s\n", msg);
        std::exit(1);
    }
}

static void restore(float * x, const float * d, int width) {
    for (int step = 1; step < 512; step *= 2) {
        for (int base = 0; base < width; base += 2*step) {
            for (int i = base; i < base+step; ++i) {
                const float a = x[i], b = x[i+step];
                x[i] = a+b;
                x[i+step] = a-b;
            }
        }
    }
    for (int i = 0; i < width; ++i) {
        x[i] *= d[i] * (1.f / std::sqrt(512.f));
    }
    ggml_bf16_t tmp[512];
    for (int i = 0; i < width; i += 512) {
        ggml_fp32_to_bf16_row_ref(x+i, tmp, 512);
        ggml_bf16_to_fp32_row(tmp, x+i, 512);
    }
}

int main(int argc, char ** argv) {
    require(argc == 4 && (!strcmp(argv[3], "q4_k") || !strcmp(argv[3], "q8_0")),
            "usage: puli-standard PULI.gguf OUT.gguf q4_k|q8_0");
    const bool q8 = !strcmp(argv[3], "q8_0");
    const auto type = q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_K;
    std::string credit = std::string("Based on Loyal Puli 30B by Loyal (https://loyal.ai) - restored and quantized to ") + argv[3];
    fprintf(stderr, "%s\n", credit.c_str());
    ggml_context * ctx = nullptr;
    auto src = gguf_init_from_file(argv[1], {true, &ctx});
    require(src && gguf_get_n_tensors(src) > 0, "cannot read source");
    auto dst = gguf_init_empty();
    gguf_set_kv(dst, src);
    gguf_set_val_u32(dst, "general.file_type", q8 ? LLAMA_FTYPE_MOSTLY_Q8_0 : LLAMA_FTYPE_MOSTLY_Q4_K_S);
    gguf_set_val_str(dst, "general.description", credit.c_str());
    int rotations = 0;
    for (int i = 0; i < gguf_get_n_tensors(src); ++i) {
        const char * name = gguf_get_tensor_name(src, i);
        if (strstr(name, ".puli_d")) continue;
        auto t = ggml_get_tensor(ctx, name);
        gguf_add_tensor(dst, t);
        if (ggml_n_dims(t) == 2) {
            gguf_set_tensor_type(dst, name, type);
            ++rotations;
        }
    }
    require(rotations == 418, "expected a Puli v2 model");
    FILE * in = fopen(argv[1], "rb");
    require(in && fseeko(in, 0, SEEK_END) == 0, "source seek failed");
    const size_t length = ftello(in);
    auto base = (const unsigned char *) mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fileno(in), 0);
    require(base != MAP_FAILED, "mmap failed");
    auto data = base + gguf_get_data_offset(src);
    FILE * out = fopen(argv[2], "wbx");
    require(out && gguf_write_to_file_ptr(dst, out, true), "destination exists or not writable");
    const size_t meta = ftello(out);
    for (int i = 0; i < gguf_get_n_tensors(dst); ++i) {
        const char * name = gguf_get_tensor_name(dst, i);
        auto t = ggml_get_tensor(ctx, name);
        auto p = data + gguf_get_tensor_offset(src, gguf_find_tensor(src, name));
        require(!fseeko(out, meta + gguf_get_tensor_offset(dst, i), SEEK_SET), "seek failed");
        if (ggml_n_dims(t) != 2) {
            require(fwrite(p, 1, ggml_nbytes(t), out) == ggml_nbytes(t), "write failed");
            continue;
        }
        std::string key(name);
        key.replace(key.rfind(".weight"), 7, ".puli_d");
        auto channel = ggml_get_tensor(ctx, key.c_str());
        const int width = t->ne[0], rows = t->ne[1];
        require(channel && channel->type == GGML_TYPE_F32 && ggml_nelements(channel) == width &&
                width % 512 == 0 && width <= 19968, "bad channel multiplier");
        auto d = (const float *)(data + gguf_get_tensor_offset(src, gguf_find_tensor(src, key.c_str())));
        const size_t stride = ggml_row_size(type, width);
        auto decode = ggml_get_type_traits(t->type)->to_float;
        require(decode != nullptr, "missing decoder");
        constexpr int chunk = 4096;
        std::vector<unsigned char> buf(stride * std::min(rows, chunk));
        auto bytes = buf.data();
        for (int start = 0; start < rows; start += chunk) {
            const int m = std::min(chunk, rows-start);
            dispatch_apply((m+15)/16, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
                float x[19968];
                for (int r = 16*j; r < std::min(m, 16*int(j+1)); ++r) {
                    decode(p + (start+r)*t->nb[1], x, width);
                    restore(x, d, width);
                    if (q8) quantize_row_q8_0_ref(x, (block_q8_0 *)(bytes+r*stride), width);
                    else    quantize_row_q4_K_ref(x, (block_q4_K *)(bytes+r*stride), width);
                }
            });
            require(fwrite(bytes, stride, m, out) == size_t(m), "matrix write failed");
        }
        if (i % 16 == 0) fprintf(stderr, "%s\n", name);
    }
    require(!fclose(out), "output close failed");
    munmap((void *)base, length);
    fclose(in);
    gguf_free(dst);
    gguf_free(src);
    ggml_free(ctx);
    fprintf(stderr, "Converted %d matrices\n", rotations);
}

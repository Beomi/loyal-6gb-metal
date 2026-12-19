// Verify the built Metal backend's cached four-trit indices against a
// Loyal GGUF. The CPU reads the original base-three digits independently.
// Run from the repository root with validation/validate-metal.sh llama.cpp MODEL.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml-metal/ggml-metal-device.h"
#include "gguf.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sys/mman.h>
#include <unistd.h>

static void require(bool ok, const char * why) {
    if (!ok) {
        std::fprintf(stderr, "Lookup cache check failed (%s)\n", why);
        std::exit(1);
    }
}

struct Reference {
    uint8_t trits[5][256];
    uint8_t inverse[121];

    Reference() {
        // Both slots recover the same tuple. The opposite sign and
        // the all-zero tuple each have a single address.
        std::fill_n(inverse, 121, 255);
        for (unsigned i = 0; i < 40; ++i) {
            const unsigned alt = 80 + (i ^ (2 + i/8));
            require(alt < 120 && inverse[alt] == 255, "duplicate alternative slot");
            inverse[alt] = inverse[i] = i;
            inverse[79 - i] = 80 - i;
        }
        inverse[120] = 40;
        for (unsigned d = 0, power = 1; d < 5; ++d, power *= 3) {
            for (unsigned byte = 0; byte < 256; ++byte) {
                trits[d][byte] = ((byte*power & 255u)*3u) >> 8;
            }
        }
    }

    void compare(const uint8_t * src, const uint32_t * cache, size_t blocks, unsigned rows) const {
        const unsigned nb = blocks/rows;
        const auto * scales = (const uint8_t *) (cache + blocks*14);
        const size_t groups = blocks/128;
        constexpr size_t workers = 6;
        dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t worker) {
            for (size_t g = groups*worker/workers; g < groups*(worker + 1)/workers; ++g) {
                const uint32_t * packed = cache + g*7*256;
                const unsigned step = g%8;
                const unsigned tile = g/8/nb;
                const unsigned ib = g/8%nb;
                unsigned offsets[8];
                const uint8_t * digits[8];
                for (unsigned j = 0; j < 8; ++j) {
                    // Four consecutive trits always share a digit plane.
                    const unsigned k = step*32 + j*4;
                    offsets[j] = k < 160 ? k%32 : k < 240 ? 32 + k%16 : 48 + k%4;
                    digits[j] = trits[k < 160 ? k/32 : k < 240 ? (k - 160)/16 : (k - 240)/4];
                }
                for (unsigned t = 0; t < 256; ++t) {
                    uint32_t words[8] = {};
                    for (unsigned i = 0; i < 7; ++i) {
                        words[i] = packed[i*256 + t];
                        words[7] |= (words[i] >> 28) << (4*i);
                    }
                    for (unsigned r = 0; r < 4; ++r) {
                        const unsigned row = tile*1024 + (t/128)*512 + r*128 + t%128;
                        const uint8_t * block = src + 54*(row*nb + ib);
                        if (step == 0) {
                            require(!std::memcmp(block + 52, scales + 2*(ib*rows + row), 2), "scale mismatch");
                        }
                        for (unsigned j = 0; j < 8; ++j) {
                            const auto * b = block + offsets[j];
                            const auto * f = digits[j];
                            const unsigned code = f[b[0]] + 3*f[b[1]] + 9*f[b[2]] + 27*f[b[3]];
                            const unsigned key = (words[2*r + j/4] >> (7*(j%4))) & 127u;
                            require(key < 121 && inverse[key] == code, "four-trit index mismatch");
                        }
                    }
                }
            }
        });
    }
};

// Report observed sparsity without assuming a particular training recipe.
// A zero weight removes one contribution. A wholly zero block or a zero
// scale would let a projection skip all 256 contributions at once.
struct WeightCounts {
    size_t negative = 0;
    size_t positive = 0;
    size_t zero_scale = 0;
    unsigned min_active = 256;
    unsigned max_active = 0;
    unsigned digits[2][256] = {};

    explicit WeightCounts(const Reference & ref) {
        for (unsigned tail = 0; tail < 2; ++tail) {
            for (unsigned byte = 0; byte < 256; ++byte) {
                for (unsigned k = 0; k < 5 - tail; ++k) {
                    const auto t = ref.trits[k][byte];
                    // The counts of -1 and +1 never exceed 256 per block.
                    digits[tail][byte] += (t == 0) + ((t == 2) << 16);
                }
            }
        }
    }

    void add(const uint8_t * src, size_t blocks) {
        for (size_t i = 0; i < blocks; ++i, src += 54) {
            unsigned pair = 0;
            for (unsigned j = 0; j < 48; ++j) {
                pair += digits[0][src[j]];
            }
            for (unsigned j = 48; j < 52; ++j) {
                pair += digits[1][src[j]];
            }
            const unsigned active = (pair & 65535u) + (pair >> 16);
            negative += pair & 65535u;
            positive += pair >> 16;
            min_active = std::min(min_active, active);
            max_active = std::max(max_active, active);
            uint16_t scale;
            std::memcpy(&scale, src + 52, sizeof(scale));
            zero_scale += (scale & 0x7fffu) == 0;
        }
    }
};

static void check_tensor(ggml_backend_t backend, std::ifstream & input, size_t offset, size_t bytes,
                         unsigned k, unsigned rows, const Reference & reference, WeightCounts & counts) {
    const size_t blocks = size_t(k/256)*rows;
    require(blocks*54 == bytes && k%256 == 0 && rows%1024 == 0, "unexpected TQ1_0 layout");
    const size_t length = (bytes + getpagesize() - 1)/getpagesize()*getpagesize();
    void * src = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require(src != MAP_FAILED, "could not allocate weight storage");
    input.seekg(offset);
    input.read((char *) src, bytes);
    require(bool(input), "incomplete tensor");
    counts.add((const uint8_t *) src, blocks);
    auto * ctx = ggml_init({1024*1024, nullptr, true});
    require(ctx, "ggml context");
    auto * dev = ggml_backend_get_device(backend);
    auto * weights = ggml_backend_dev_buffer_from_host_ptr(dev, src, bytes, bytes);
    require(weights, "Metal source buffer");
    ggml_backend_buffer_set_usage(weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ1_0, k, rows);
    require(ggml_backend_tensor_alloc(weights, tensor, src) == GGML_STATUS_SUCCESS, "weight allocation");

    auto * data = static_cast<ggml_metal_buffer_t>(weights->context);
    const auto result = ggml_metal_buffer_lut_weights(data, tensor, true);
    require(result.metal && result.offs == 0, "missing packed buffer");
    require(ggml_metal_buffer_lut_weights(data, tensor, true).metal == result.metal, "cache miss on reuse");
    id<MTLBuffer> packed = (__bridge id<MTLBuffer>) result.metal;
    const size_t expected = blocks*58;
    require(packed.length == expected, "incorrect cache size");
    if (rows == 1024) {
        const auto plain = ggml_metal_buffer_lut_weights(data, tensor, false);
        require(plain.metal && plain.metal != result.metal, "layouts share a cache key");
        require(ggml_metal_buffer_lut_weights(data, tensor, true).metal == result.metal,
                "plain and balanced weights cannot coexist");
    }
    auto copy = [packed.device newBufferWithLength:expected options:MTLResourceStorageModeShared];
    auto queue = [packed.device newCommandQueue];
    require(copy && queue, "Metal readback allocation");
    auto cb = [queue commandBuffer];
    auto blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:packed sourceOffset:0 toBuffer:copy destinationOffset:0 size:expected];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    require(cb.status == MTLCommandBufferStatusCompleted, "readback failure");
    reference.compare((const uint8_t *) src, (const uint32_t *) copy.contents, blocks, rows);
    ggml_backend_buffer_free(weights);
    ggml_free(ctx);
    munmap(src, length);
}

int main(int argc, char ** argv) {
    @autoreleasepool {
        require(argc == 2, "expected the path of the Loyal GGUF");
        require(!ggml_metal_tq1_ordered(), "disable ordered lookup before checking the balanced cache");
        auto * model = gguf_init_from_file(argv[1], {true, nullptr});
        require(model, "invalid GGUF");
        std::ifstream input(argv[1], std::ios::binary);
        ggml_backend_load_all();
        auto * backend = ggml_backend_init_by_name("MTL0", nullptr);
        require(backend, "Metal initialization");
        const Reference reference;
        WeightCounts counts(reference);
        size_t total = 0, tensors = 0;
        for (int64_t i = 0; i < gguf_get_n_tensors(model); ++i) {
            if (gguf_get_tensor_type(model, i) != GGML_TYPE_TQ1_0) {
                continue;
            }
            @autoreleasepool {
                const int64_t * shape = gguf_get_tensor_ne(model, i);
                require(shape[0] > 0 && shape[0] <= 17408 && shape[1] > 0 && shape[1] <= 17408 &&
                        shape[2] == 1 && shape[3] == 1, "unexpected Loyal weight shape");
                const size_t bytes = gguf_get_tensor_size(model, i);
                const size_t start = gguf_get_data_offset(model) + gguf_get_tensor_offset(model, i);
                check_tensor(backend, input, start, bytes, shape[0], shape[1], reference, counts);
                total += bytes/54;
                ++tensors;
            }
        }
        require(tensors == 400 && total == 95027200, "incomplete Loyal weights");
        std::printf("Weight counts (-1, 0, +1) = %zu, %zu, %zu\n",
                    counts.negative, total*256 - counts.negative - counts.positive, counts.positive);
        std::printf("Nonzero weights per 256 = %u to %u, zero scales = %zu\n",
                    counts.min_active, counts.max_active, counts.zero_scale);
        std::printf("PASS: %zu tensors, %zu scales, %zu trits, %zu packed bytes\n",
                    tensors, total, total*256, total*58);
        ggml_backend_free(backend);
        gguf_free(model);
    }
}

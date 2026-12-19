// Measure logical table reads in isolation on a 32-lane Metal device.
// Build from the repository root with
//   clang++ -std=c++17 -O3 -fobjc-arc validation/bench-bit-tables.mm -framework Foundation -framework Metal -o bench-bit-tables
// Run ./bench-bit-tables 51 model/loyal-6gb.gguf or omit the model to
// generate indices. With a GGUF, shared_81 and the optional
// shared_121_balanced probe use real weight indices.
// With the local build, run ./bench-bit-tables --balance 51 model/loyal-6gb.gguf
// to test the same addresses after the Metal cache reordering step.
// Run ./bench-bit-tables --sweep 25 model/loyal-6gb.gguf to vary the
// number of trits per index, tokens per read and rows per thread. This
// probe omits table generation and the rest of the inference graph.
// Timings are GPU execution times. The reported logical bandwidth includes
// repeated reads of the same entries and does not represent DRAM traffic.
#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static const char * source = R"msl(
#include <metal_stdlib>
using namespace metal;

template<bool shuffle, ushort slots = 81>
kernel void table_sum(
        device const uint * codes, device const uint4 * seed, device uint4 * out,
        constant uint & steps,
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    // Load once. Leave out the actual model's table construction, barriers
    // between refills, scaling, attention and other layers.
    threadgroup uint4 table[2][8][slots];
    uint4 entries[8];
    if (shuffle) {
        #pragma unroll
        for (short j = 0; j < 8; ++j) {
            entries[j] = seed[81*j + lane];
        }
    } else {
        for (uint i = tid; i < 2*8*slots; i += 256) {
            const uint slot = i%slots;
            const uint j = (i/slots)%8;
            uint key = slot;
            if (slots == 121) {
                // The probe uses arbitrary values. Both physical slots
                // of a repeated key receive the corresponding seed.
                if (slot == 120) {
                    key = 40;
                } else if (slot >= 80) {
                    const uint copy = slot - 80;
                    key = copy ^ (2 + copy/8);
                } else if (slot >= 40) {
                    key = slot + 1;
                }
            }
            table[i/(8*slots)][j][slot] = seed[81*j + key];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    codes += (group%16)*steps*7*256 + tid;
    uint4 sum[4] = {};
    #pragma unroll 1
    for (uint step = 0; step < steps; ++step) {
        uint w[8] = {};
        #pragma unroll
        for (short i = 0; i < 7; ++i) {
            w[i] = codes[(step*7 + i)*256];
        }
        #pragma unroll
        for (short i = 0; i < 7; ++i) {
            w[7] |= (w[i] >> 28) << (4*i);
        }
        #pragma unroll
        for (short r = 0; r < 4; ++r) {
            #pragma unroll
            for (short j = 0; j < 8; ++j) {
                const uint index = (w[2*r + j/4] >> (7*(j%4))) & 127u;
                if (shuffle) {
                    sum[r] += simd_shuffle(entries[j], ushort(index));
                } else {
                    sum[r] += table[step%2][j][index];
                }
            }
        }
    }
    #pragma unroll
    for (short r = 0; r < 4; ++r) {
        out[(group*4 + r)*256 + tid] = sum[r];
    }
}
template [[host_name("shared")]] kernel decltype(table_sum<false>) table_sum<false>;
template [[host_name("registers")]] kernel decltype(table_sum<true>) table_sum<true>;
template [[host_name("copies")]] kernel decltype(table_sum<false,121>) table_sum<false,121>;
)msl";

constexpr uint32_t groups = 1024;
constexpr uint32_t threads = 256;
constexpr uint32_t steps = 64;
constexpr uint32_t tiles = 16;
constexpr size_t input_words = tiles*steps*7*threads;
constexpr size_t output_words = groups*threads*4*4;
constexpr uint64_t logical_bytes = uint64_t(groups)*threads*steps*4*8*16;

static void require(bool ok, const char * msg) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", msg);
        std::exit(1);
    }
}

// The optional model probe checks both the source tensor and its vector
// layout. Only bytes of blk.0.ffn_gate.weight at revision 0508997ee5 are
// used. Timings exclude this preparation.
static void check_digest(const void * data, size_t bytes, const char * expected) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    require(bytes <= UINT32_MAX, "Unexpected checksum input size");
    CC_SHA256(data, CC_LONG(bytes), digest);
    char hex[2*CC_SHA256_DIGEST_LENGTH + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        std::snprintf(hex + 2*i, 3, "%02x", unsigned(digest[i]));
    }
    require(std::strcmp(hex, expected) == 0, "Wrong model revision or packed indices");
}

static std::vector<uint8_t> read_gate(const char * path) {
    constexpr size_t stride = 54;
    constexpr int blocks = 20;
    std::vector<uint8_t> weights(17408*blocks*stride);
    FILE * file = std::fopen(path, "rb");
    require(file && fseeko(file, 1011139104, SEEK_SET) == 0, "Could not seek to the gate weights");
    require(std::fread(weights.data(), 1, weights.size(), file) == weights.size(), "Incomplete gate weights");
    std::fclose(file);
    check_digest(weights.data(), weights.size(), "37f773a3e00a481446340905bfa32e9989504d21b7583a3713d48fe96566216a");
    return weights;
}

static unsigned gate_digit(const uint8_t * b, unsigned k) {
    constexpr unsigned p3[] = {1, 3, 9, 27, 81};
    const unsigned pos = k < 160 ? k%32 : k < 240 ? 32 + k%16 : 48 + k%4;
    const unsigned n = k < 160 ? k/32 : k < 240 ? (k - 160)/16 : (k - 240)/4;
    return ((b[pos]*p3[n] & 255u)*3u) >> 8;
}

static void model_codes(uint32_t * data, const char * path) {
    constexpr size_t stride = 54;
    constexpr int blocks = 20;
    const auto weights = read_gate(path);
    constexpr unsigned p3[] = {1, 3, 9, 27, 81};
    for (unsigned tile = 0; tile < tiles; ++tile) {
        for (unsigned s = 0; s < steps; ++s) {
            for (unsigned t = 0; t < threads; ++t) {
                uint32_t w[8] = {};
                for (unsigned r = 0; r < 4; ++r) {
                    const unsigned row = tile*1024 + (t/128)*512 + r*128 + t%128;
                    const auto * b = weights.data() + (row*blocks + s/8)*stride;
                    for (unsigned j = 0; j < 8; ++j) {
                        unsigned code = 0;
                        for (unsigned d = 0; d < 4; ++d) {
                            const unsigned k = s%8*32 + j*4 + d;
                            const unsigned digit = gate_digit(b, k);
                            code += p3[d]*digit;
                        }
                        w[r*2 + j/4] |= code << (7*(j%4));
                    }
                }
                for (int j = 0; j < 7; ++j) {
                    data[((tile*steps + s)*7 + j)*threads + t] = w[j] | (((w[7] >> (4*j)) & 15u) << 28);
                }
            }
        }
    }
    check_digest(data, input_words*sizeof(uint32_t), "13108072caf05af56ad5f68df3a1aaff487a5904d043bb279352e28f184d9743");
}

// Rebuild the table assignment on the CPU with explicit occupancy arrays.
// Each row of 32 lanes can use a different copy of the same value.
static void check_assignment(const uint32_t * plain, const uint32_t * actual) {
    for (unsigned t = 0; t < threads; t += 32) {
        uint32_t input[32][8] = {}, output[32][8] = {};
        for (unsigned lane = 0; lane < 32; ++lane) {
            for (unsigned i = 0; i < 7; ++i) {
                const unsigned off = i*threads + t + lane;
                input[lane][i] = plain[off];
                output[lane][i] = actual[off];
                input[lane][7] |= (plain[off] >> 28) << (4*i);
                output[lane][7] |= (actual[off] >> 28) << (4*i);
            }
        }
        for (unsigned i = 0; i < 32; ++i) {
            const unsigned shift = 7*(i%4);
            unsigned primary[32];
            bool used[121] = {};
            unsigned count[8] = {};
            for (unsigned lane = 0; lane < 32; ++lane) {
                const unsigned key = (input[lane][i/4] >> shift) & 127u;
                require(key < 81, "Invalid CPU index");
                const unsigned k = key == 40 ? 120 : key - unsigned(key > 40);
                primary[lane] = k;
                if (!used[k]) {
                    used[k] = true;
                    ++count[k%8];
                }
            }
            for (unsigned round = 0; round < 10; ++round) {
                const unsigned group = round < 5 ? round : 9 - round;
                for (unsigned bank = 0; bank < 8; ++bank) {
                    const unsigned other = bank ^ (group + 2);
                    if (count[bank] < count[other] + 2) {
                        continue;
                    }
                    const unsigned k = 8*group + bank;
                    const unsigned alt = 8*group + other;
                    const unsigned from = used[k] ? k : 80 + k;
                    const unsigned to = used[k] ? 80 + alt : alt;
                    if (used[from]) {
                        require(!used[to], "Both copies of a lookup are active");
                        used[from] = false;
                        used[to] = true;
                        --count[bank];
                        ++count[other];
                    }
                }
            }
            for (unsigned lane = 0; lane < 32; ++lane) {
                const unsigned k = primary[lane];
                const unsigned got = (output[lane][i/4] >> shift) & 127u;
                const unsigned expected = used[k] ? k : 80 + (k ^ (2 + k/8));
                require(got == expected, "Reordered key differs from the CPU reference");
            }
        }
    }
}

// Run the same cache construction shaders as the engine. Pack the entire
// weight tensor so the SIMD groups match those in llama.cpp.
// Only the selected 16 tiles and 64 steps enter the timed probe.
static void balance_codes(id<MTLCommandQueue> queue, const char * model, const char * shader,
                          const uint32_t * reference, uint32_t * dst) {
    constexpr unsigned rows = 17408;
    constexpr unsigned nb = 20;
    constexpr unsigned blocks = rows*nb;
    auto device = queue.device;
    NSError * error = nil;
    NSString * msl = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:shader]
                                              encoding:NSUTF8StringEncoding error:&error];
    require(msl != nil, "Cannot read the generated mul_mv Metal source. Run ./build.sh first.");
    auto options = [MTLCompileOptions new];
    options.preprocessorMacros = @{@"GGML_METAL_EMBED_LIBRARY": @1};
    auto lib = [device newLibraryWithSource:msl options:options error:&error];
    if (!lib) {
        NSLog(@"%@", error);
        require(false, "Could not compile the generated Metal source");
    }
    auto pipeline = [&](NSString * name) {
        NSError * err = nil;
        auto fn = [lib newFunctionWithName:name];
        require(fn != nil, "Missing cache kernel in the generated source");
        auto p = [device newComputePipelineStateWithFunction:fn error:&err];
        require(p && p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= threads,
                "Unsupported cache pipeline");
        return p;
    };
    auto pack = pipeline(@"kernel_tq1_lut_weights");
    auto balance = pipeline(@"kernel_tq1_lut_balance_121");
    const auto gate = read_gate(model);
    auto input = [device newBufferWithBytes:gate.data() length:gate.size() options:MTLResourceStorageModeShared];
    auto cache = [device newBufferWithLength:blocks*58 options:MTLResourceStorageModeShared];
    auto cb = [queue commandBuffer];
    auto enc = [cb computeCommandEncoder];
    require(input && cache && enc, "Could not allocate the weight cache");
    const unsigned shape[] = {blocks, rows};
    [enc setComputePipelineState:pack];
    [enc setBuffer:input offset:0 atIndex:0];
    [enc setBuffer:cache offset:0 atIndex:1];
    [enc setBytes:shape length:sizeof(shape) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(blocks/256, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:balance];
    [enc setBuffer:cache offset:0 atIndex:0];
    [enc setBytes:shape length:sizeof(shape) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(blocks/128, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    require(cb.status == MTLCommandBufferStatusCompleted, "Cache construction failed");

    const auto * packed = static_cast<const uint32_t *>(cache.contents);
    for (unsigned tile = 0; tile < tiles; ++tile) {
        for (unsigned s = 0; s < steps; ++s) {
            const unsigned group = tile*nb*8 + s;
            const unsigned start = (tile*steps + s)*7*threads;
            const auto * src = packed + group*7*threads;
            std::copy_n(src, 7*threads, dst + start);

            check_assignment(reference + start, src);
        }
    }
}

static void make_codes(uint32_t * data, int limit) {
    std::mt19937 rng(173311);
    for (uint32_t i = 0; i < tiles*steps; ++i) {
        uint32_t w[8] = {};
        for (uint32_t t = 0; t < threads; ++t) {
            // For the broadcast control each group of 32 lanes shares codes.
            if (limit != 1 || t%32 == 0) {
                for (auto & word : w) {
                    word = 0;
                    for (int j = 0; j < 4; ++j) {
                        word |= uint32_t(rng()%(limit == 1 ? 81 : limit)) << (7*j);
                    }
                }
            }
            for (int j = 0; j < 7; ++j) {
                data[(i*7 + j)*threads + t] = w[j] | (((w[7] >> (4*j)) & 15u) << 28);
            }
        }
    }
}

static void check(const uint32_t * codes, const uint32_t * table, const uint32_t * result) {
    // Check all four rows and word pairs on both sides of SIMD boundaries.
    for (uint32_t group : {0, 7, 15, 18, 255, 1023}) {
        for (uint32_t t : {0, 1, 31, 32, 56, 127, 128, 255}) {
            uint32_t sums[4][4] = {};
            for (uint32_t s = 0; s < steps; ++s) {
                const uint32_t start = ((group%tiles)*steps + s)*7*threads + t;
                uint32_t w[8] = {};
                for (int j = 0; j < 7; ++j) {
                    w[j] = codes[start + j*threads];
                    w[7] |= (w[j] >> 28) << (4*j);
                }
                for (int r = 0; r < 4; ++r) {
                    for (int j = 0; j < 8; ++j) {
                        uint32_t slot = (w[2*r + j/4] >> (7*(j%4))) & 127u;
                        require(slot < 81, "Invalid lookup index");
                        for (int elem = 0; elem < 4; ++elem) {
                            sums[r][elem] += table[(81*j + slot)*4 + elem];
                        }
                    }
                }
            }
            for (int r = 0; r < 4; ++r) {
                for (int elem = 0; elem < 4; ++elem) {
                    require(sums[r][elem] == result[((group*4 + r)*threads + t)*4 + elem],
                            "Incorrect GPU accumulation");
                }
            }
        }
    }
}

static double measure(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline, id<MTLBuffer> input,
                      id<MTLBuffer> seed, id<MTLBuffer> dst, unsigned count) {
    auto cb = [queue commandBuffer];
    auto enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:input offset:0 atIndex:0];
    [enc setBuffer:seed offset:0 atIndex:1];
    [enc setBuffer:dst offset:0 atIndex:2];
    [enc setBytes:&steps length:sizeof(steps) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    require(cb.status == MTLCommandBufferStatusCompleted, "Table dispatch failed");
    const double sec = cb.GPUEndTime - cb.GPUStartTime;
    require(sec > 0, "Device timestamps unavailable");
    return sec;
}

static const char * sweep_source = R"msl(
#include <metal_stdlib>
using namespace metal;

// V is a vector of uint words. Each word carries two independent 16-bit sums.
// Vary group width, rows per thread and read order. Reuse up to eight
// prefilled tables within the 32 KiB threadgroup memory budget.
template<typename V, ushort entries, ushort bits, ushort rows, bool reorder>
kernel void sweep_sum(
        device const uint * codes, device const V * seed, device V * out,
        constant uint & steps,
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint capacity = 32768/(sizeof(V)*entries);
    constexpr uint slots = capacity >= 8 ? 8 : capacity >= 4 ? 4 : capacity >= 2 ? 2 : 1;
    constexpr uint words = 8*bits/32;
    constexpr uint mask = (1u << bits) - 1;
    threadgroup V table[slots][entries];
    for (uint i = tid; i < slots*entries; i += 256) {
        table[i/entries][i%entries] = seed[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    codes += (group%(64/rows))*rows*steps*words*256 + tid;
    V sum[rows] = {};
    #pragma unroll 1
    for (uint s = 0; s < steps; ++s) {
        #pragma unroll
        for (short r = 0; r < rows; ++r) {
            uint w[words];
            #pragma unroll
            for (short i = 0; i < words; ++i) {
                w[i] = codes[((r*steps + s)*words + i)*256];
            }
            #pragma unroll
            for (short i = 0; i < 8; ++i) {
                const uint j = reorder ? (5*i)%8 : i;
                const uint key = (w[j*bits/32] >> (j*bits%32)) & mask;
                sum[r] += table[j%slots][key];
            }
        }
    }
    #pragma unroll
    for (short r = 0; r < rows; ++r) {
        out[(group*rows + r)*256 + tid] = sum[r];
    }
}
)msl";

struct SweepCase {
    unsigned trits, entries, pairs, rows, order;
};

// Store 512 indices from each of the first 16,384 gate rows. The probe
// uses bytes or 16-bit indices so group widths are directly comparable.
// Pad the final group of each 256-channel scale block with zero trits.
static void sweep_codes(uint32_t * out, const std::vector<uint8_t> & gate, unsigned trits) {
    const unsigned bits = trits <= 5 ? 8 : 16;
    const unsigned per_word = 32/bits;
    const unsigned count = (256 + trits - 1)/trits;
    for (unsigned r = 0; r < 16384; ++r) {
        for (unsigned i = 0; i < 512; i += per_word) {
            uint32_t word = 0;
            for (unsigned j = 0; j < per_word; ++j) {
                const unsigned offset = ((i + j)%count)*trits;
                const auto * b = gate.data() + (r*20 + (i + j)/count)*54;
                unsigned key = 0;
                for (int d = int(trits) - 1; d >= 0; --d) {
                    const unsigned pos = offset + d;
                    key = 3*key + (pos < 256 ? gate_digit(b, pos) : 1u);
                }
                word |= key << (j*bits);
            }
            out[(r/256*512/per_word + i/per_word)*256 + r%256] = word;
        }
    }
}

static void check_sweep(const uint32_t * codes, const uint32_t * seed, const uint32_t * result,
                        const SweepCase & cfg, unsigned n_groups) {
    const unsigned bits = cfg.trits <= 5 ? 8 : 16;
    const unsigned per_word = 32/bits;
    const unsigned capacity = 32768/(cfg.pairs*4*cfg.entries);
    const unsigned slots = capacity >= 8 ? 8 : capacity >= 4 ? 4 : capacity >= 2 ? 2 : 1;
    for (unsigned g : {0u, 1u, 15u, 17u, 55u, n_groups - 1}) {
        for (unsigned r = 0; r < cfg.rows; ++r) {
            for (unsigned tid : {0, 5, 15, 31, 33, 127, 191, 255}) {
                const unsigned tile = (g%(64/cfg.rows))*cfg.rows + r;
                uint32_t sum[4] = {};
                for (unsigned i = 0; i < 512; ++i) {
                    const auto word = codes[(tile*512/per_word + i/per_word)*256 + tid];
                    const unsigned key = (word >> (i%per_word*bits)) & ((1u << bits) - 1);
                    require(key < cfg.entries, "Invalid ternary key");
                    for (unsigned k = 0; k < cfg.pairs; ++k) {
                        sum[k] += seed[(i%slots*cfg.entries + key)*cfg.pairs + k];
                    }
                }
                for (unsigned k = 0; k < cfg.pairs; ++k) {
                    const unsigned pos = ((g*cfg.rows + r)*256 + tid)*cfg.pairs + k;
                    require(sum[k] == result[pos], "Incorrect GPU accumulation");
                }
            }
        }
    }
}

static int sweep(int runs, const char * model) {
    const auto gate = read_gate(model);
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    require(device && queue, "No Metal command queue");
    std::vector<SweepCase> cases;
    NSMutableString * code = [NSMutableString stringWithUTF8String:sweep_source];
    id<MTLBuffer> inputs[9];
    const auto shared = MTLResourceStorageModeShared;
    for (unsigned trits = 3, entries = 27; trits <= 8; ++trits, entries *= 3) {
        const unsigned bits = trits <= 5 ? 8 : 16;
        inputs[trits] = [device newBufferWithLength:16384*512*(bits/8) options:shared];
        require(inputs[trits] != nil, "No sweep input buffer");
        sweep_codes(static_cast<uint32_t *>(inputs[trits].contents), gate, trits);
        for (unsigned pairs : {1, 2, 4}) {
            if (entries*pairs*4 > 32768) {
                continue;
            }
            for (unsigned order : {0, 1}) {
                for (unsigned rows : {2, 4, 8}) {
                    NSString * instance = [NSString stringWithFormat:@"sweep_sum<%s,%u,%u,%u,%u>",
                            pairs == 1 ? "uint" : pairs == 2 ? "uint2" : "uint4", entries, bits, rows, order];
                    [code appendFormat:@"template [[host_name(\"s%zu\")]] kernel decltype(%@) %@;\n",
                            cases.size(), instance, instance];
                    cases.push_back({trits, entries, pairs, rows, order});
                }
            }
        }
    }
    NSError * error = nil;
    auto lib = [device newLibraryWithSource:code options:nil error:&error];
    if (!lib) {
        NSLog(@"%@", error);
        return 1;
    }
    auto seed = [device newBufferWithLength:32768 options:shared];
    auto dst = [device newBufferWithLength:(8u << 20) options:shared];
    require(seed && dst, "Sweep buffer allocation failed");
    std::mt19937 rng(53872);
    auto * values = static_cast<uint32_t *>(seed.contents);
    for (int i = 0; i < 8192; ++i) {
        // Both halves stay below 65,536 after all 512 additions.
        values[i] = (rng() & 63u) | ((rng() & 63u) << 16);
    }
    NSMutableArray<id<MTLComputePipelineState>> * kernels = [NSMutableArray array];
    std::vector<size_t> order;
    std::vector<std::vector<double>> times(cases.size());
    for (size_t i = 0; i < cases.size(); ++i) {
        NSString * name = [NSString stringWithFormat:@"s%zu", i];
        auto p = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
        require(p && p.maxTotalThreadsPerThreadgroup >= threads && p.threadExecutionWidth == 32, "Unsupported pipeline");
        [kernels addObject:p];
        order.push_back(i);
    }
    for (int it = -1; it < runs; ++it) {
        std::shuffle(order.begin(), order.end(), rng);
        for (size_t k : order) {
            @autoreleasepool {
                const auto & cfg = cases[k];
                // Vary the number of threadgroups to read 4 GiB per dispatch.
                const unsigned count = 8192/(cfg.pairs*cfg.rows);
                auto input = inputs[cfg.trits];
                const double sec = measure(queue, kernels[k], input, seed, dst, count);
                if (it < 0 || it == runs - 1) {
                    check_sweep(static_cast<const uint32_t *>(input.contents), values,
                            static_cast<const uint32_t *>(dst.contents), cfg, count);
                }
                if (it >= 0) {
                    times[k].push_back(sec);
                }
            }
        }
    }
    constexpr uint64_t logical = uint64_t(4) << 30;
    std::fprintf(stderr, "GPU %s\n", device.name.UTF8String);
    std::printf("{\"runs\":%d,\"logical_bytes_per_dispatch\":%llu,\"cases\":[\n", runs, (unsigned long long) logical);
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto & cfg = cases[i];
        auto & samples = times[i];
        std::sort(samples.begin(), samples.end());
        const double sec = samples[runs/2];
        // Each uint holds two token sums. Discount unused trits in the
        // final group as if processing complete 256-channel blocks.
        const unsigned per_block = (256 + cfg.trits - 1)/cfg.trits;
        const double useful = double(logical)/2*256/per_block;
        std::printf("{\"trits\":%u,\"entries\":%u,\"tokens_per_read\":%u,\"rows_per_thread\":%u,"
                    "\"read_order\":%u,\"median_ms\":%.6f,\"logical_tb_s\":%.6f,\"trillion_trits_s\":%.6f}%s\n",
                    cfg.trits, cfg.entries, cfg.pairs*2, cfg.rows, cfg.order, sec*1.e3, logical/sec*1.e-12,
                    useful/sec*1.e-12, i + 1 == cases.size() ? "" : ",");
    }
    std::printf("]}\n");
    return 0;
}

int main(int argc, char ** argv) {
    @autoreleasepool {
        const bool grouped = argc > 1 && std::strcmp(argv[1], "--sweep") == 0;
        const bool balanced = argc > 1 && std::strcmp(argv[1], "--balance") == 0;
        const char * shader = "llama.cpp/build/ggml/src/ggml-metal/autogenerated/ggml-metal-embed-mul_mv.metal";
        if (balanced && argc == 5) {
            shader = argv[4];
            --argc;
        }
        if (grouped || balanced) {
            require(argc == 4, "Expected --sweep RUNS GGUF or --balance RUNS GGUF [METAL_SOURCE]");
            --argc;
            ++argv;
        }
        char * end = nullptr;
        const long requested = argc >= 2 ? std::strtol(argv[1], &end, 10) : 21;
        require(argc <= 3 && (!end || *end == 0) && requested > 0 && requested <= INT32_MAX && requested%2,
                "Expected an odd positive run count and an optional GGUF path");
        const int runs = int(requested);
        if (grouped) {
            return sweep(runs, argv[2]);
        }
        const bool model = argc == 3;
        auto device = MTLCreateSystemDefaultDevice();
        require(device != nil, "No Metal device");
        auto queue = [device newCommandQueue];
        NSError * error = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:nil error:&error];
        if (!lib) {
            NSLog(@"%@", error);
            return 1;
        }
        const auto shared = MTLResourceStorageModeShared;
        id<MTLBuffer> codes[4];
        require(queue != nil, "No Metal command queue");
        const int limits[3] = {81, 32, 1};
        for (int i = 0; i < 3; ++i) {
            codes[i] = [device newBufferWithLength:input_words*4 options:shared];
            require(codes[i] != nil, "Index buffer allocation failed");
            auto * data = static_cast<uint32_t *>(codes[i].contents);
            if (i == 0 && model) {
                model_codes(data, argv[2]);
            } else {
                make_codes(data, limits[i]);
            }
        }
        if (balanced) {
            codes[3] = [device newBufferWithLength:input_words*4 options:shared];
            require(codes[3] != nil, "Reordered index buffer allocation failed");
            balance_codes(queue, argv[2], shader, static_cast<const uint32_t *>(codes[0].contents),
                    static_cast<uint32_t *>(codes[3].contents));
        }
        auto seed = [device newBufferWithLength:81*8*16 options:shared];
        auto dst = [device newBufferWithLength:output_words*4 options:shared];
        require(queue && seed && dst, "Metal allocation failed");
        std::mt19937 rng(55721);
        auto * bank = static_cast<uint32_t *>(seed.contents);
        for (int i = 0; i < 81*8*4; ++i) {
            bank[i] = (rng()&127u) | ((rng()&127u) << 16);
        }
        auto tables = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"shared"] error:&error];
        auto regs = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"registers"] error:&error];
        require(tables && regs && tables.threadExecutionWidth == 32 && regs.threadExecutionWidth == 32 &&
                tables.maxTotalThreadsPerThreadgroup >= threads && regs.maxTotalThreadsPerThreadgroup >= threads,
                "This probe requires a 32-lane Metal device and groups of 256 threads");
        std::vector<int> order = {0,1,2,3};
        id<MTLComputePipelineState> copies = nil;
        if (balanced) {
            copies = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"copies"] error:&error];
            require(copies && copies.threadExecutionWidth == 32 && copies.maxTotalThreadsPerThreadgroup >= threads,
                    "Unsupported balanced table pipeline");
            order.push_back(4);
        }
        const char * names[] = {"shared_81", "shared_32", "shared_broadcast", "shuffle_32", "shared_121_balanced"};
        const int indices[] = {0, 1, 2, 1, 3};
        std::vector<double> times[5];
        for (int it = -2; it < runs; ++it) {
            std::shuffle(order.begin(), order.end(), rng);
            for (int mode : order) {
                @autoreleasepool {
                    auto input = codes[indices[mode]];
                    auto pipeline = mode == 3 ? regs : (mode == 4 ? copies : tables);
                    const double sec = measure(queue, pipeline, input, seed, dst, groups);
                    if (it == -2 || it == runs - 1) {
                        auto original = mode == 4 ? codes[0] : input;
                        check(static_cast<const uint32_t *>(original.contents), bank,
                              static_cast<const uint32_t *>(dst.contents));
                    }
                    if (it >= 0) {
                        times[mode].push_back(sec);
                    }
                }
            }
        }
        std::fprintf(stderr, "GPU %s\n", device.name.UTF8String);
        std::printf("{\"model_indices\":%s,", model ? "true" : "false");
        if (balanced) {
            std::printf("\"tables_checked\":%u,\"indices_checked\":%u,", tiles*steps*8, tiles*steps*threads*32);
        }
        std::printf("\"runs\":%d,\"logical_bytes_per_dispatch\":%llu,\"results\":{\n",
                    runs, (unsigned long long) logical_bytes);
        for (size_t mode = 0; mode < order.size(); ++mode) {
            auto sorted = times[mode];
            std::sort(sorted.begin(), sorted.end());
            const double sec = sorted[sorted.size()/2];
            std::printf("\"%s\":{\"median_ms\":%.6f,\"logical_tb_s\":%.6f,\"times_ms\":[",
                        names[mode], sec*1.e3, logical_bytes*1.e-12/sec);
            for (int i = 0; i < runs; ++i) {
                std::printf("%s%.6f", i ? "," : "", times[mode][i]*1.e3);
            }
            std::printf("]}%s\n", mode + 1 == order.size() ? "" : ",");
        }
        std::printf("}}\n");
    }
}

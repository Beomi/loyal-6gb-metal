#include "common.h"
#include "dequantize.h"
#include "fa_common.metal"

// TODO: this is quite ugly. in the future these types will be hardcoded in the kernel, but for now keep them as
//       template to be able to explore different combinations

#define FA_TYPES \
    half,  \
    half,  \
    half,  \
    float, \
    float, \
    float

#define FA_TYPES_BF \
    bfloat, \
    bfloat, \
    bfloat, \
    float,  \
    float,  \
    half

#define FA_TYPES_F32 \
    half,  \
    float, \
    float, \
    float, \
    float, \
    float

typedef decltype(kernel_flash_attn_ext<FA_TYPES, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 64, 64>) flash_attn_ext_t;

template [[host_name("kernel_flash_attn_ext_f16_dk32_dv32"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  32,  32>;
template [[host_name("kernel_flash_attn_ext_f16_dk40_dv40"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  40,  40>;
template [[host_name("kernel_flash_attn_ext_f16_dk48_dv48"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  48,  48>;
template [[host_name("kernel_flash_attn_ext_f16_dk64_dv64"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  64,  64>;
template [[host_name("kernel_flash_attn_ext_f16_dk72_dv72"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  72,  72>;
template [[host_name("kernel_flash_attn_ext_f16_dk80_dv80"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  80,  80>;
template [[host_name("kernel_flash_attn_ext_f16_dk96_dv96"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  96,  96>;
template [[host_name("kernel_flash_attn_ext_f16_dk96_dv64"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  96,  64>;
template [[host_name("kernel_flash_attn_ext_f16_dk112_dv112")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  112, 112>;
template [[host_name("kernel_flash_attn_ext_f16_dk128_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  128, 128>;
template [[host_name("kernel_flash_attn_ext_f16_dk128_dv96" )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  128, 96>;
template [[host_name("kernel_flash_attn_ext_f16_dk192_dv192")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  192, 192>;
template [[host_name("kernel_flash_attn_ext_f16_dk192_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  192, 128>;
template [[host_name("kernel_flash_attn_ext_f16_dk256_dv256")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  256, 256>;
template [[host_name("kernel_flash_attn_ext_f16_dk320_dv256")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  320, 256>;
template [[host_name("kernel_flash_attn_ext_f16_dk512_dv512")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  512, 512>;
template [[host_name("kernel_flash_attn_ext_f16_dk576_dv512")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  576, 512>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_bf16_dk32_dv32"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 32,  32>;
template [[host_name("kernel_flash_attn_ext_bf16_dk40_dv40"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 40,  40>;
template [[host_name("kernel_flash_attn_ext_bf16_dk48_dv48"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 48,  48>;
template [[host_name("kernel_flash_attn_ext_bf16_dk64_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 64,  64>;
template [[host_name("kernel_flash_attn_ext_bf16_dk72_dv72"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 72,  72>;
template [[host_name("kernel_flash_attn_ext_bf16_dk80_dv80"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 80,  80>;
template [[host_name("kernel_flash_attn_ext_bf16_dk96_dv96"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 96,  96>;
template [[host_name("kernel_flash_attn_ext_bf16_dk96_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 96,  64>;
template [[host_name("kernel_flash_attn_ext_bf16_dk112_dv112")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 112, 112>;
template [[host_name("kernel_flash_attn_ext_bf16_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 128, 128>;
template [[host_name("kernel_flash_attn_ext_bf16_dk128_dv96" )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 128, 96>;
template [[host_name("kernel_flash_attn_ext_bf16_dk192_dv192")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 192, 192>;
template [[host_name("kernel_flash_attn_ext_bf16_dk192_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 192, 128>;
template [[host_name("kernel_flash_attn_ext_bf16_dk256_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 256, 256>;
template [[host_name("kernel_flash_attn_ext_bf16_dk320_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 320, 256>;
template [[host_name("kernel_flash_attn_ext_bf16_dk512_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 512, 512>;
template [[host_name("kernel_flash_attn_ext_bf16_dk576_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 576, 512>;
#endif

#undef FA_TYPES
#undef FA_TYPES_BF
#undef FA_TYPES_F32

// Pack one 8-token slab of a single KV head in SIMD matrix order. A K tile
// is transposed and a V tile is not. When the cache has row lists, gather
// during the pack so each KV value is read and written just once.
template<bool gather>
kernel void kernel_tq1_prefill_pack(
        device const half * k,
        device const half * v,
        device const int * rows,
        device half2 * packed_k,
        device half2 * packed_v,
        uint2 group [[threadgroup_position_in_grid]],
        uint2 grid [[threadgroups_per_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 sk[8*64];
    threadgroup half4 sv[8*64];
    const uint input = group.x*8*1024 + group.y*256;
    const uint block = (group.y*grid.x + group.x)*1024;
    if (gather) {
        const int row = rows[group.x*8 + sg];
        const uint src = uint(max(row, 0))*256 + group.y*64;
        FOR_UNROLL (short j = 0; j < 2; ++j) {
            const ushort col = j*32 + lane;
            sk[sg*64 + col] = row >= 0 ? ((device const half4 *) k)[src + col] : half4(0.0h);
            sv[sg*64 + col] = row >= 0 ? ((device const half4 *) v)[src + col] : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        simdgroup_half8x8 a, b;
        const short tile = j*8 + sg;
        if (gather) {
            simdgroup_load(a, (threadgroup half *) sk + tile*8, 256, 0, true);
            simdgroup_load(b, (threadgroup half *) sv + tile*8, 256);
        } else {
            simdgroup_load(a, k + input + tile*8, 1024, 0, true);
            simdgroup_load(b, v + input + tile*8, 1024);
        }
        const uint index = block + tile*32 + lane;
        packed_k[index] = half2(a.thread_elements()[0], a.thread_elements()[1]);
        packed_v[index] = half2(b.thread_elements()[0], b.thread_elements()[1]);
    }
}

typedef decltype(kernel_tq1_prefill_pack<false>) kernel_tq1_prefill_pack_t;
template [[host_name("kernel_tq1_prefill_dense")]] kernel kernel_tq1_prefill_pack_t kernel_tq1_prefill_pack<false>;
template [[host_name("kernel_tq1_prefill_rows")]]  kernel kernel_tq1_prefill_pack_t kernel_tq1_prefill_pack<true>;

// Four 8-query tiles reuse the same keys and values. Preserve the general
// kernel's 8-by-64 mask classification, online softmax and FP32 sum order.
// While computing QK for a block, finish the previous block's PV product.
// The output stays in registers between blocks.
kernel void kernel_tq1_prefill_f16(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const half2 * k,
        device const half2 * v,
        device const char * mask,
        device const char * blocks,
        device float * dst,
        threadgroup half2 * query [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short tiles = 4;
    const uint first = group.x*32;
    const uint head = group.y;
    const uint kv_head = head/6;
    const uint nb = args.ne11/64;
    const ushort row = ((lane/4) & 4) + ((lane/2)%4);
    q += first*args.nb01 + head*args.nb02;
    k += kv_head*nb*8192;
    v += kv_head*nb*8192;
    mask += first*args.nb31;
    blocks += group.x*tiles*nb;

    threadgroup float * score = (threadgroup float *) (query + tiles*1024);
    threadgroup float * factor = score + 32*64;
    simdgroup_float8x8 out[tiles][4];
    float denom[tiles], peak[tiles];
    FOR_UNROLL (short r = 0; r < tiles; ++r) {
        denom[r] = 0.0f;
        peak[r] = -FLT_MAX/2;
        FOR_UNROLL (short j = 0; j < 4; ++j) {
            out[r][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }

        // Pack Q in the same lane layout as the 8x8 matrix fragments.
        device const float2 * src = (device const float2 *) (q + (8*r + sg)*args.nb01);
        const ushort element = ((sg & 4) << 2) | ((lane & 2) << 2) | ((sg & 3) << 1) | (lane & 1);
        FOR_UNROLL (short j = 0; j < 4; ++j) {
            const ushort tile = lane/4 + j*8;
            query[r*1024 + tile*32 + element] = half2(src[tile*4 + lane%4]);
        }
        ((threadgroup float2 *) score)[(r*8 + sg)*32 + lane] = float2(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint previous = nb;
    for (uint ib = 0; ib < nb; ++ib) {
        char state[tiles];
        char any = 0;
        FOR_UNROLL (short r = 0; r < tiles; ++r) {
            state[r] = blocks[r*nb + ib];
            any |= state[r];
        }
        if (!any) {
            continue;
        }

        // Initially P is zero. Use a valid V block to avoid reading a
        // masked cache slot before the first nonempty block.
        if (previous == nb) {
            previous = ib;
        }
        simdgroup_float8x8 dots[tiles];
        FOR_UNROLL (short r = 0; r < tiles; ++r) {
            dots[r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        #pragma unroll 2
        for (short tile = 0; tile < 8; ++tile) {
            simdgroup_float8x8 prob[tiles];
            FOR_UNROLL (short r = 0; r < tiles; ++r) {
                simdgroup_load(prob[r], score + r*8*64 + tile*8, 64);
            }
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                const short t = tile*4 + j;
                const half2 key = k[ib*8192 + sg*1024 + t*32 + lane];
                const half2 val = v[previous*8192 + tile*1024 + (sg*4 + j)*32 + lane];
                simdgroup_half8x8 mk, mv;
                mk.thread_elements()[0] = key.x;
                mk.thread_elements()[1] = key.y;
                mv.thread_elements()[0] = val.x;
                mv.thread_elements()[1] = val.y;
                FOR_UNROLL (short r = 0; r < tiles; ++r) {
                    const half2 pair = query[r*1024 + t*32 + lane];
                    simdgroup_half8x8 mq;
                    mq.thread_elements()[0] = pair.x;
                    mq.thread_elements()[1] = pair.y;
                    simdgroup_multiply_accumulate(dots[r], mq, mk, dots[r]);
                    simdgroup_multiply_accumulate(out[r][j], prob[r], mv, out[r][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short r = 0; r < tiles; ++r) {
            simdgroup_store(dots[r], score + r*8*64 + sg*8, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short r = 0; r < tiles; ++r) {
            const short j = r*8 + sg;
            threadgroup float2 * p = (threadgroup float2 *) (score + 64*j) + lane;
            float scale = 1.0f;
            if (state[r]) {
                float2 z = *p*args.scale;
                if (state[r] == 1) {
                    device const half2 * m = (device const half2 *) (mask + j*args.nb31);
                    z += float2(m[ib*32 + lane]);
                }
                const float prior = peak[r];
                peak[r] = simd_max(max(prior, max(z.x, z.y)));
                scale = exp(prior - peak[r]);
                const float2 prob = exp(z - peak[r]);
                denom[r] = denom[r]*scale + simd_sum(prob.x + prob.y);
                *p = prob;
            } else {
                *p = 0.0f;
            }
            if (lane == 0) {
                factor[j] = scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short r = 0; r < tiles; ++r) {
            const float scale = factor[r*8 + row];
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                out[r][j].thread_elements()[0] *= scale;
                out[r][j].thread_elements()[1] *= scale;
            }
        }
        previous = ib;
    }

    // Finish the final pending PV product, if any.
    if (previous != nb) {
        FOR_UNROLL (short tile = 0; tile < 8; ++tile) {
            simdgroup_float8x8 prob[tiles];
            FOR_UNROLL (short r = 0; r < tiles; ++r) {
                simdgroup_load(prob[r], score + 8*r*64 + tile*8, 64);
            }
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                const half2 val = v[previous*8192 + tile*1024 + (sg*4 + j)*32 + lane];
                simdgroup_half8x8 mv;
                mv.thread_elements()[0] = val.x;
                mv.thread_elements()[1] = val.y;
                FOR_UNROLL (short r = 0; r < tiles; ++r) {
                    simdgroup_multiply_accumulate(out[r][j], prob[r], mv, out[r][j]);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        FOR_UNROLL (short r = 0; r < tiles; ++r) {
            factor[r*8 + sg] = denom[r] == 0.0f ? 0.0f : 1.0f/denom[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (short r = 0; r < tiles; ++r) {
        const float norm = factor[r*8 + row];
        FOR_UNROLL (short j = 0; j < 4; ++j) {
            out[r][j].thread_elements()[0] *= norm;
            out[r][j].thread_elements()[1] *= norm;
            simdgroup_store(out[r][j], dst + ((first + r*8)*24 + head)*256 + (sg*4 + j)*8, 24*256);
        }
    }
}

// Stream each KV vector through all the query heads owned by this SIMD
// group. Each lane keeps eight of the 256 channels for each query head.
struct tq1_online_head {
    float4 q0, q1;
    float4 o0, o1;
    float peak, norm;
};

template<short H>
inline void tq1_stream_step(
        thread tq1_online_head (&heads)[H],
        device const half4 * keys,
        device const half4 * values,
        uint i, float scale, float bias) {
    const float4 k0 = float4(keys[i]);
    const float4 k1 = float4(keys[i + 32]);
    const float4 v0 = float4(values[i]);
    const float4 v1 = float4(values[i + 32]);
    FOR_UNROLL (short r = 0; r < H; ++r) {
        thread tq1_online_head & h = heads[r];
        const float score = simd_sum(dot(k0, h.q0) + dot(k1, h.q1))*scale + bias;
        const float peak = max(h.peak, score);
        const float factor = exp(h.peak - peak);
        const float p = exp(score - peak);
        h.o0 = h.o0*factor + p*v0;
        h.o1 = h.o1*factor + p*v1;
        h.norm = h.norm*factor + p;
        h.peak = peak;
    }
}

template<bool gather, short H>
kernel void kernel_tq1_stream_heads(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const half4 * keys,
        device const half4 * values,
        device const half * mask,
        device const int * rows,
        device float4 * out,
        uint2 group [[threadgroup_position_in_grid]],
        uint2 grid [[threadgroups_per_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    // In a causal prompt, later queries have more keys to visit. Start
    // with the longest prefixes and keep the four KV groups of each
    // query together. Each head still visits its keys in the same order.
    const uint task = group.y*grid.x + group.x;
    const uint query = H == 6 ? grid.x - 1 - task/4 : group.x;
    const uint head  = H == 6 ? task%4*6 : group.y*H;
    const uint kv = head/6;
    tq1_online_head heads[H];
    FOR_UNROLL (short r = 0; r < H; ++r) {
        device const float4 * src = (device const float4 *) (q + query*args.nb01 + (head + r)*args.nb02);
        heads[r].q0 = float4(half4(src[lane]));
        heads[r].q1 = float4(half4(src[lane + 32]));
        heads[r].o0 = 0.0f;
        heads[r].o1 = 0.0f;
        heads[r].peak = -FLT_MAX/2;
        heads[r].norm = 0.0f;
    }

    // For a zero-bias contiguous prefix, resolve the row list once.
    // The general loop below also handles gaps, bias and reordered rows.
    mask += query*(args.nb31/sizeof(half));
    int last = -1;
    int hole = args.ne11;
    const int first = gather ? rows[0] : 0;
    bool plain = first >= 0;
    for (int t = lane; t < args.ne11; t += 32) {
        if (mask[t] > -MAXHALF) {
            last = t;
            plain = plain && mask[t] == 0 && (!gather || uint(rows[t]) == uint(first) + uint(t));
        } else {
            hole = min(hole, t);
        }
    }
    const int end = simd_max(last) + 1;
    const bool holes = simd_min(hole) < end;
    const uint channel = kv*64 + lane;
    if (simd_all(plain) && !holes) {
        #pragma unroll 2
        for (int t = 0; t < end; ++t) {
            const uint i = (uint(first) + uint(t))*256 + channel;
            tq1_stream_step<H>(heads, keys, values, i, args.scale, 0.0f);
        }
    } else {
        #pragma unroll 1
        for (int t = 0; t < end; ++t) {
            const int pos = gather ? rows[t] : t;
            const float bias = float(mask[t]);
            if (pos < 0 || (holes && bias <= -MAXHALF)) {
                continue;
            }
            const uint i = uint(pos)*256 + channel;
            tq1_stream_step<H>(heads, keys, values, i, args.scale, bias);
        }
    }
    FOR_UNROLL (short r = 0; r < H; ++r) {
        const float scale = heads[r].norm == 0.0f ? 0.0f : 1.0f/heads[r].norm;
        const uint base = (query*24 + head + r)*64 + lane;
        out[base] = heads[r].o0*scale;
        out[base + 32] = heads[r].o1*scale;
    }
}

typedef decltype(kernel_tq1_stream_heads<false, 2>) kernel_tq1_stream_t;
template [[host_name("kernel_tq1_stream_dense")]]   kernel kernel_tq1_stream_t kernel_tq1_stream_heads<false, 2>;
template [[host_name("kernel_tq1_stream_rows")]]    kernel kernel_tq1_stream_t kernel_tq1_stream_heads<true,  2>;
template [[host_name("kernel_tq1_stream_dense_6")]] kernel kernel_tq1_stream_t kernel_tq1_stream_heads<false, 6>;
template [[host_name("kernel_tq1_stream_rows_6")]]  kernel kernel_tq1_stream_t kernel_tq1_stream_heads<true,  6>;

// With only a few queries, split each pair of heads across eight SIMD
// groups. Compute the online softmax factors in parallel, then consume
// the values in key order to retain the rounding of tq1_stream_step.
template<bool gather>
kernel void kernel_tq1_stream_short(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const half4 * keys,
        device const half * values,
        device const half * mask,
        device const int * rows,
        device float * out,
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort width = 256;
    constexpr ushort groups = width/32;
    const uint query = group.x;
    const uint head = group.y*2;
    const uint kv = head/6;
    device const float4 * q0 = (device const float4 *) (q + query*args.nb01 + head*args.nb02);
    device const float4 * q1 = (device const float4 *) (q + query*args.nb01 + (head + 1)*args.nb02);
    const float4 q0a = float4(half4(q0[lane]));
    const float4 q0b = float4(half4(q0[lane + 32]));
    const float4 q1a = float4(half4(q1[lane]));
    const float4 q1b = float4(half4(q1[lane + 32]));
    mask += query*(args.nb31/sizeof(half));

    threadgroup float2 scores[width];
    threadgroup int positions[width];
    threadgroup float2 maxima[groups];
    threadgroup float4 factors[width];
    const float2 empty = float2(-FLT_MAX/2);
    float2 peak = empty;
    float2 norm = 0.0f;
    float2 sum = 0.0f;
    for (int base = 0; base < args.ne11; base += width) {
        const ushort count = min(int(width), args.ne11 - base);
        #pragma unroll 2
        for (ushort i = sg; i < count; i += groups) {
            const int t = base + i;
            const int pos = gather ? rows[t] : t;
            const float bias = float(mask[t]);
            if (pos < 0 || bias <= -MAXHALF) {
                if (lane == 0) {
                    positions[i] = -1;
                }
                continue;
            }
            const uint idx = uint(pos)*256 + kv*64 + lane;
            const float4 a = float4(keys[idx]);
            const float4 b = float4(keys[idx + 32]);
            const float2 dot2 = float2(dot(a, q0a) + dot(b, q0b), dot(a, q1a) + dot(b, q1b));
            const float2 score = simd_sum(dot2)*args.scale + bias;
            if (lane == 0) {
                scores[i] = score;
                positions[i] = pos;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Prefix maxima within each group of 32 consecutive keys.
        const bool valid = tid < count && positions[tid] >= 0;
        const float2 score = valid ? scores[tid] : empty;
        float2 local = score;
        FOR_UNROLL (ushort j = 0; j < 5; ++j) {
            const ushort distance = 1u << j;
            const float2 other = simd_shuffle_up(local, distance);
            if (lane >= distance) {
                local = max(local, other);
            }
        }
        const float2 prev = simd_shuffle_up(local, ushort(1));
        if (lane == 31) {
            maxima[sg] = local;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Include previous SIMD groups and all earlier 256-key tiles.
        const float2 part = maxima[lane%groups];
        const float2 carry = simd_max(lane < sg ? part : empty);
        const float2 before = max(max(peak, carry), lane ? prev : empty);
        const float2 after = max(before, score);
        peak = max(peak, simd_max(part));
        if (tid < count) {
            factors[tid] = valid ? exp(float4(before, score) - after.xyxy) : float4(1, 1, 0, 0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each thread owns one value channel. A masked key contributes
        // zero and leaves the previous sum unchanged. Clamp before the
        // load because select evaluates both of its arguments.
        #pragma unroll 8
        for (ushort i = 0; i < count; ++i) {
            const int pos = positions[i];
            const float4 f = factors[i];
            const uint idx = uint(max(0, pos))*1024 + kv*256 + tid;
            const float v = select(0.0f, float(values[idx]), pos >= 0);
            // Preserve the fused operation used for each 128-channel
            // half by the M1 Max streaming kernel.
            if (tid < 128) {
                sum = fma(f.zw, float2(v), sum*f.xy);
            } else {
                sum = fma(sum, f.xy, f.zw*v);
            }
            norm = fma(norm, f.xy, f.zw);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float2 inv = select(float2(0.0f), 1.0f/norm, norm != 0.0f);
    const uint offset = (query*24 + head)*256 + tid;
    out[offset] = sum.x*inv.x;
    out[offset + 256] = sum.y*inv.y;
}

typedef decltype(kernel_tq1_stream_short<false>) kernel_tq1_stream_short_t;
template [[host_name("kernel_tq1_stream_dense_short")]] kernel kernel_tq1_stream_short_t kernel_tq1_stream_short<false>;
template [[host_name("kernel_tq1_stream_rows_short")]]  kernel kernel_tq1_stream_short_t kernel_tq1_stream_short<true>;

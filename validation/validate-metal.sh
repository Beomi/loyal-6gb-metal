#!/bin/sh
set -eu
umask 077
V=$(cd "$(dirname "$0")" && pwd)
# Optional second argument for a full check against the original Loyal GGUF.
model=${2:-}
if [ -n "$model" ]; then
    if [ ! -f "$model" ] || [ ! -r "$model" ]; then
        echo "Cannot read $model" >&2
        exit 1
    fi
    if [ "${model#/}" = "$model" ]; then model=$PWD/$model; fi
fi
cd "${1:-$V/../llama.cpp}"
D=build/ggml/src
scratch=$(/usr/bin/mktemp -d "${TMPDIR:-/tmp}/tq1-verify.XXXXXXXX")
clean_tests() {
    /bin/rm -f "$scratch/check-transform" "$scratch/check-layout" "$scratch/check-dot" "$scratch/check-pups" "$scratch/check-puli" "$scratch/check-q3" "$scratch/check-rms" "$scratch/check-prefill" "$scratch/check-lut4" \
        "$scratch/general.bin" "$scratch/packed.bin" "$scratch/metal.log" "$scratch/check-lut-cache"
    /bin/rmdir "$scratch"
}
trap clean_tests EXIT
for test in check-dot check-pups check-puli check-q3 check-rms check-layout check-transform check-prefill check-lut4; do
    /usr/bin/c++ -std=c++17 -O3 -Iggml/include -Iggml/src "$V/$test.cpp" -o "$scratch/$test" \
        "$D/libggml.a" "$D/libggml-cpu.a" "$D/ggml-blas/libggml-blas.a" -framework Accelerate \
        "$D/ggml-metal/libggml-metal.a" "$D/libggml-base.a" -lm -framework Foundation -framework Metal -framework MetalKit
done
run_case() {
    kernel=$1
    shift
    "$@" 2>"$scratch/metal.log" || { tail -n 30 "$scratch/metal.log" >&2; return 1; }
    if grep -Ei 'kernel not found|failed to (build|compile)' "$scratch/metal.log"; then return 1; fi
    if [ -n "$kernel" ]; then
        /usr/bin/grep -m 1 -F "loaded $kernel" "$scratch/metal.log" || { echo "Missing required Metal dispatch: $kernel" >&2; return 1; }
    fi
}
run_case kernel_mul_mm env GGML_METAL_PULI_ALL_BITS=0 GGML_METAL_PULI_BIT_PREFILL=0 "$scratch/check-puli"
grep -m 1 'loaded kernel_puli_popcount ' "$scratch/metal.log"
run_case kernel_puli_popcount_4 env GGML_METAL_PULI_ALL_BITS=1 GGML_METAL_PULI_BIT_PREFILL=0 "$scratch/check-puli"
grep -m 1 'loaded kernel_puli_linear_q5' "$scratch/metal.log"
grep -m 1 'loaded kernel_puli_linear_q8' "$scratch/metal.log"
if grep -q 'loaded kernel_mul_mm.*_puli_' "$scratch/metal.log"; then exit 1; fi
run_case kernel_mul_mv_id_pups_f32 env GGML_METAL_PUPS_BIT_LINEAR=1 "$scratch/check-pups"
grep -m 1 'loaded kernel_bit_linear_f16' "$scratch/metal.log"
grep -m 1 'loaded kernel_bit_linear_f32' "$scratch/metal.log"
# Use the same vocabulary weights for paired and single-token projections.
# Only the explicit model argument enables the full TQ1 cache check.
set -- "$scratch/check-q3"
if [ -n "$model" ]; then
    set -- "$@" "$model"
elif [ -f "$V/../model/loyal-6gb.gguf" ]; then
    set -- "$@" "$V/../model/loyal-6gb.gguf"
fi
unset FUSED RESIDUAL FORCE_FLOAT CHECK_FLOAT CHECK_TQ1_SCRATCH CHECK_TQ1_RECURRENT TQ1_BATCH_TEST TQ1_TAIL_TEST CHECK_Q3_VECTORS
unset GGML_METAL_TQ1_BIT_PREFILL GGML_METAL_TQ1_BIT_ORDERED GGML_METAL_TQ1_BIT_LUT GGML_METAL_TQ1_LUT_CACHE GGML_METAL_TQ1_LUT_BALANCE GGML_METAL_TRACE_DISPATCH
export MAX_N=8 GGML_METAL_TQ1_POPCOUNT=1 GGML_METAL_TQ1_VERIFY=1 GGML_METAL_TQ1_PREFILL=1
if grep -q 'kernel void kernel_tq1_lut4_8' ggml/src/ggml-metal/kernels/mul_mv.metal; then
    if [ -n "$model" ]; then
        /usr/bin/c++ -std=c++17 -O3 -fobjc-arc -Iggml/include -Iggml/src "$V/check-lut-cache.mm" \
            -o "$scratch/check-lut-cache" "$D/libggml.a" "$D/libggml-cpu.a" "$D/ggml-blas/libggml-blas.a" \
            "$D/ggml-metal/libggml-metal.a" "$D/libggml-base.a" -lm -framework Accelerate \
            -framework Foundation -framework Metal -framework MetalKit
        run_case kernel_tq1_lut_balance_121 env GGML_METAL_TQ1_BIT_PREFILL=1 GGML_METAL_TRACE_DISPATCH=1 \
            "$scratch/check-lut-cache" "$model"
        test "$(grep -c '^METAL_LUT_BALANCE ' "$scratch/metal.log")" = 400
    fi
    run_case kernel_tq1_lut4_8_balanced env GGML_METAL_TQ1_BIT_PREFILL=1 GGML_METAL_TRACE_DISPATCH=1 "$scratch/check-lut4"
    grep -m 1 -x "METAL_LUT_BALANCE 1024 1024 8" "$scratch/metal.log"
    grep -m 1 -x "METAL_DISPATCH kernel_tq1_lut4_blocks_balanced 6 1 1" "$scratch/metal.log"
    for width in 1 2 3 4; do
        grep -m 1 -F "METAL_DISPATCH kernel_tq1_bit_batch_$width " "$scratch/metal.log"
    done
    grep -m 1 -F "METAL_LUT_SHAPE 1 1024 508" "$scratch/metal.log"
    test "$(grep -cx 'METAL_DISPATCH kernel_tq1_pack_weights 7 1 1' "$scratch/metal.log")" = 2
    test "$(grep -cx 'METAL_DISPATCH kernel_tq1_lut_weights 4 1 1' "$scratch/metal.log")" = 10
    test "$(grep -cx 'METAL_DISPATCH kernel_q3_K_pack_weights 257 1 1' "$scratch/metal.log")" = 6
    grep -m 1 -F "METAL_LUT_SHAPE 1 1024 24" "$scratch/metal.log"
    grep -m 1 -x "METAL_DISPATCH kernel_tq1_lut4_blocks 6 1 1" "$scratch/metal.log"
    grep -m 1 -x "METAL_DISPATCH kernel_tq1_lut4_reduce 4 6 1" "$scratch/metal.log"
    grep -m 1 -x "METAL_DISPATCH kernel_tq1_block_2 26 1 1" "$scratch/metal.log"
    grep -m 1 -x "METAL_DISPATCH kernel_tq1_block_3 26 1 1" "$scratch/metal.log"
    for count in 32 3; do
        grep -m 1 -x "METAL_MASK_BATCH 32 32 $count" "$scratch/metal.log"
    done
    grep -m 1 -F "METAL_DISPATCH kernel_tq1_lut_attn 6 9 1" "$scratch/metal.log"
    grep -m 1 -F "METAL_DISPATCH kernel_tq1_lut_swiglu 17 9 1" "$scratch/metal.log"
    grep -m 1 -F "METAL_DISPATCH kernel_tq1_bit_gate 3 4 1" "$scratch/metal.log"
    grep -m 1 -F "METAL_DISPATCH kernel_mul_mv_f16_f32_4 24 8 1" "$scratch/metal.log"
    grep -m 1 -F "METAL_DISPATCH kernel_tq1_bit_gate_4 3 127 1" "$scratch/metal.log"
    if grep -Eq '^METAL_DISPATCH kernel_(mul_mm|mul_mv_mma|tq1_batch_|tq1_q8_mma)' "$scratch/metal.log"; then
        echo "Unexpected matrix kernel during bit prefill" >&2
        exit 1
    fi
    run_case kernel_tq1_lut4_8 env GGML_METAL_TQ1_BIT_PREFILL=1 GGML_METAL_TRACE_DISPATCH=1 \
        GGML_METAL_TQ1_LUT_BALANCE=0 "$scratch/check-lut4"
    if grep -Eq '^METAL_LUT_BALANCE |^METAL_DISPATCH .*_balanced ' "$scratch/metal.log"; then
        echo "Unexpected lookup reordering with balancing disabled" >&2
        exit 1
    fi
    run_case kernel_tq1_lut4_8 env GGML_METAL_TQ1_BIT_PREFILL=1 GGML_METAL_TRACE_DISPATCH=1 \
        GGML_METAL_TQ1_LUT_CACHE=0 "$scratch/check-lut4"
    grep -m 1 -F "METAL_DISPATCH kernel_tq1_lut_weights " "$scratch/metal.log"
    if grep -Eq '^METAL_LUT_BALANCE |^METAL_DISPATCH .*_balanced ' "$scratch/metal.log"; then
        echo "Unexpected lookup reordering with streamed weights" >&2
        exit 1
    fi
    run_case kernel_tq1_lut4_blocks_balanced env GGML_METAL_TQ1_BIT_PREFILL=1 GGML_METAL_TRACE_DISPATCH=1 \
        CHECK_TQ1_SCRATCH=1 "$scratch/check-lut4"
    grep -m 1 -F 'METAL_TQ1_SCRATCH alloc ' "$scratch/metal.log"
    grep -m 1 -F 'METAL_TQ1_SCRATCH reuse ' "$scratch/metal.log"
    grep -m 1 -F 'METAL_DISPATCH kernel_tq1_lut4_8_balanced ' "$scratch/metal.log"

    # The two recurrent variants must both run at 64 tokens and above.
    # At 63, test both original kernels to cover the short prompt cutoff.
    run_case kernel_tq1_lut_recurrent_save env GGML_METAL_TQ1_BIT_PREFILL=1 GGML_METAL_TRACE_DISPATCH=1 \
        CHECK_TQ1_RECURRENT=1 "$scratch/check-lut4"
    for kernel in kernel_tq1_lut_recurrent kernel_tq1_lut_recurrent_save; do
        test "$(grep -c "^METAL_DISPATCH $kernel " "$scratch/metal.log")" = 9
        grep -m 1 -x "METAL_DISPATCH $kernel 6 8 1" "$scratch/metal.log"
        test "$(grep -cx "METAL_DISPATCH $kernel 6 64 1" "$scratch/metal.log")" = 3
    done
    for kernel in kernel_tq1_bit_fwht_gdn kernel_tq1_bit_fwht_save; do
        grep -m 1 -x "METAL_DISPATCH $kernel 6 63 1" "$scratch/metal.log"
    done

    # Exercise all four batch widths on the pure bit-plane route. A
    # decoder fallback alone could match the numbers without testing it.
    run_case kernel_tq1_bit_batch_4 env GGML_METAL_TQ1_BIT_PREFILL=1 GGML_METAL_TRACE_DISPATCH=1 \
        GGML_METAL_TQ1_BIT_LUT=0 "$scratch/check-lut4"
    for width in 1 2 3 4; do
        grep -m 1 -F "METAL_DISPATCH kernel_tq1_bit_batch_${width} " "$scratch/metal.log"
        grep -m 1 -F "METAL_DISPATCH kernel_mul_mv_tq1_popcount_${width} " "$scratch/metal.log"
    done
    if grep -Eq '^METAL_LUT_BALANCE |^METAL_DISPATCH kernel_(mul_mm|mul_mv_mma|tq1_batch_|tq1_q8_mma|tq1_lut|tq1_ordered)' "$scratch/metal.log"; then
        echo "Unexpected matrix or lookup dispatch during bit-plane validation" >&2
        exit 1
    fi

    for cache in 1 0; do
        run_case kernel_tq1_lut4_ordered env GGML_METAL_TQ1_BIT_PREFILL=1 GGML_METAL_TRACE_DISPATCH=1 \
            GGML_METAL_TQ1_BIT_ORDERED=1 GGML_METAL_TQ1_LUT_CACHE="$cache" "$scratch/check-lut4"
        grep -m 1 -x 'METAL_DISPATCH kernel_tq1_lut4_ordered 7 2 1' "$scratch/metal.log"
        grep -m 1 -x 'METAL_DISPATCH kernel_tq1_lut4_ordered 8 32 1' "$scratch/metal.log"
        grep -m 1 -x 'METAL_DISPATCH kernel_tq1_ordered_weights 8 1 1' "$scratch/metal.log"
        if grep -Eq '^METAL_LUT_BALANCE |^METAL_DISPATCH kernel_(mul_mm|mul_mv_mma|tq1_batch_|tq1_q8_mma|tq1_lut4_8|tq1_lut4_blocks|tq1_lut_weights)' "$scratch/metal.log"; then
            echo "Unexpected kernel during ordered lookup" >&2
            exit 1
        fi
    done
    run_case kernel_mul_mv_packed_q3_K_2 env GGML_METAL_TQ1_BIT_PREFILL=1 GGML_METAL_TRACE_DISPATCH=1 \
        CHECK_Q3_VECTORS=1 "$@"
    grep -m 1 -F "METAL_DISPATCH kernel_mul_mv_packed_q3_K_2 206 33 1" "$scratch/metal.log"
    if grep -Eq '^METAL_DISPATCH kernel_(mul_mm|mul_mv_mma|tq1_head_)' "$scratch/metal.log"; then
        echo "Unexpected matrix kernel for vocabulary logits" >&2
        exit 1
    fi
    run_case kernel_tq1_stream_rows env GGML_METAL_TQ1_BIT_PREFILL=1 GGML_METAL_TRACE_DISPATCH=1 \
        "$scratch/check-prefill" "$scratch/packed.bin"
    grep -m 1 -F "METAL_DISPATCH kernel_tq1_stream_dense_6 65 4 1" "$scratch/metal.log"
    grep -m 1 -F "METAL_DISPATCH kernel_flash_attn_ext_vec_f16_dk256_dv256 1 24 " "$scratch/metal.log"
    grep -m 1 -x "METAL_DISPATCH kernel_tq1_stream_rows_short 2 12 1" "$scratch/metal.log"
    grep -m 1 -x "METAL_DISPATCH kernel_tq1_stream_dense_short 3 12 1" "$scratch/metal.log"
    test "$(grep -cx 'METAL_DISPATCH kernel_tq1_stream_rows_short 4 12 1' "$scratch/metal.log")" = 5
    test "$(grep -cx 'METAL_DISPATCH kernel_tq1_stream_rows_short 6 12 1' "$scratch/metal.log")" = 3
    test "$(grep -cx 'METAL_DISPATCH kernel_tq1_stream_dense_short 7 12 1' "$scratch/metal.log")" = 2
    test "$(grep -cx 'METAL_DISPATCH kernel_tq1_stream_rows_short 8 12 1' "$scratch/metal.log")" = 4
    grep -m 1 -x "METAL_DISPATCH kernel_tq1_stream_rows 9 12 1" "$scratch/metal.log"
    grep -m 1 -F "METAL_DISPATCH kernel_tq1_stream_rows_6 508 4 1" "$scratch/metal.log"
    test "$(grep -cx 'METAL_DISPATCH kernel_tq1_stream_rows_6 71 4 1' "$scratch/metal.log")" = 2
    test "$(grep -cx 'METAL_DISPATCH kernel_tq1_stream_dense_short 5 12 1' "$scratch/metal.log")" = 3
    if grep '^METAL_DISPATCH kernel_flash_attn' "$scratch/metal.log" | grep -qv '^METAL_DISPATCH kernel_flash_attn_ext_vec_'; then
        echo "Unexpected matrix attention in the bit test" >&2
        exit 1
    fi
fi
if grep -q 'kernel void kernel_tq1_prefill_f16' ggml/src/ggml-metal/kernels/fa_f16.metal; then
    run_case "" env GGML_METAL_TQ1_PREFILL=0 "$scratch/check-prefill" "$scratch/general.bin"
    run_case "" env GGML_METAL_TRACE_DISPATCH=1 "$scratch/check-prefill" "$scratch/packed.bin"
    grep -m 1 -x "METAL_DISPATCH kernel_tq1_prefill_gdn 16 48 1" "$scratch/metal.log"
    grep -m 1 -x "METAL_DISPATCH kernel_tq1_prefill_gdn 16 48 2" "$scratch/metal.log"
    if ! grep -q 'loaded kernel_flash_attn_ext_tensor' "$scratch/metal.log"; then
        for kernel in kernel_tq1_prefill_dense kernel_tq1_prefill_rows kernel_tq1_prefill_f16; do
            grep -m 1 -F "loaded $kernel" "$scratch/metal.log"
        done
    fi
    for kernel in kernel_tq1_prefill_gdn kernel_tq1_prefill_transpose kernel_tq1_prefill_heads; do
        grep -m 1 -F "loaded $kernel" "$scratch/metal.log"
    done
    /usr/bin/cmp "$scratch/general.bin" "$scratch/packed.bin"
    echo "Attention, recurrent outputs and saved states match the general kernels."
fi
if grep -q -F 'kernel void kernel_tq1_transform(' ggml/src/ggml-metal/kernels/mul_mv.metal; then
    run_case kernel_tq1_gdn_fwht "$scratch/check-transform" 0
    /usr/bin/grep -m 1 -F 'loaded kernel_tq1_swiglu_fwht' "$scratch/metal.log"
    for guard in 1 2 3 4; do
        run_case "" "$scratch/check-transform" "$guard"
        if /usr/bin/grep -E 'loaded kernel_tq1_(gdn|swiglu)_fwht' "$scratch/metal.log"; then
            echo "Unexpected TQ1 transform in guard case $guard" >&2
            exit 1
        fi
    done
fi
if grep -q -F 'inline void tq1_unpack_five(' ggml/src/ggml-metal/kernels/mul_mv.metal; then
    run_case kernel_tq1_q8_mma "$scratch/check-layout" aligned
    /usr/bin/grep -m 1 -F 'loaded kernel_tq1_batch_32' "$scratch/metal.log"
    run_case kernel_mul_mv_tq1_popcount_8 env GGML_METAL_TQ1_VERIFY=0 "$scratch/check-layout" aligned
fi
if grep -qE 'tq1_unpack_five|const uint dest = .*nb.*rows' ggml/src/ggml-metal/kernels/mul_mv.metal; then
    run_case kernel_tq1_q8_mma "$scratch/check-layout"
    /usr/bin/grep -m 1 -F 'loaded kernel_tq1_batch_32' "$scratch/metal.log"
    run_case kernel_mul_mv_tq1_popcount_8 env GGML_METAL_TQ1_VERIFY=0 "$scratch/check-layout"
fi
run_case kernel_mul_mv_tq1_popcount_1 "$scratch/check-dot"
if grep -q 'kernel void kernel_tq1_q8_mma' ggml/src/ggml-metal/kernels/mul_mv.metal; then
    run_case kernel_tq1_q8_mma env FUSED=1 RESIDUAL=1 "$scratch/check-dot"
    /usr/bin/grep -m 1 -F 'loaded kernel_mul_mv_tq1_popcount_add_4' "$scratch/metal.log"
else
    run_case kernel_mul_mv_tq1_popcount_add_8 env FUSED=1 RESIDUAL=1 "$scratch/check-dot"
fi
if grep -q 'kernel_tq1_rec_front' ggml/src/ggml-metal/kernels/unary.metal; then
    run_case kernel_mul_mv_tq1_popcount_add_6 env TQ1_TAIL_TEST=1 FUSED=1 RESIDUAL=1 "$scratch/check-dot"
fi
run_case "" env FUSED=1 FORCE_FLOAT=1 CHECK_FLOAT=1 "$scratch/check-dot"
if grep -q 'kernel void kernel_tq1_batch_pack' ggml/src/ggml-metal/kernels/mul_mv.metal; then
    run_case kernel_tq1_batch_32 env TQ1_BATCH_TEST=1 FUSED=1 RESIDUAL=1 MAX_N=256 "$scratch/check-dot"
    if grep -q 'kernel void kernel_tq1_prefill_pack32' ggml/src/ggml-metal/kernels/mul_mv.metal; then
        /usr/bin/grep -m 1 -F 'loaded kernel_tq1_prefill_pack32' "$scratch/metal.log"
    fi
    for width in 16 24; do
        /usr/bin/grep -m 1 -F "loaded kernel_tq1_batch_$width" "$scratch/metal.log"
    done
    run_case "" env TQ1_BATCH_TEST=1 FORCE_FLOAT=1 CHECK_FLOAT=1 MAX_N=33 "$scratch/check-dot"
    if /usr/bin/grep -q 'loaded kernel_tq1_batch_' "$scratch/metal.log"; then
        echo "Unexpected half precision path in FP32 test" >&2
        exit 1
    fi
fi
run_case kernel_tq1_rms_fwht_q8 "$scratch/check-rms"
run_case kernel_mul_mv_packed_q3_K "$@"
if grep -q -F 'inline void tq1_unpack_five(' ggml/src/ggml-metal/kernels/mul_mv.metal; then
    /usr/bin/python3 "$V/check-five.py"
elif grep -q -F 'simd_shuffle(q - (q >> 31)' ggml/src/ggml-metal/kernels/mul_mv.metal; then
    /usr/bin/python3 "$V/check-ones.py"
else
    /usr/bin/python3 "$V/check-masks.py"
fi

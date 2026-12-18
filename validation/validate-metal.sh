#!/bin/sh
set -eu
umask 077
V=$(cd "$(dirname "$0")" && pwd)
cd "${1:-$V/../llama.cpp}"
D=build/ggml/src
scratch=$(/usr/bin/mktemp -d "${TMPDIR:-/tmp}/tq1-verify.XXXXXXXX")
clean_tests() {
    /bin/rm -f "$scratch/check-transform" "$scratch/check-layout" "$scratch/check-dot" "$scratch/check-q3" "$scratch/check-rms" "$scratch/metal.log"
    /bin/rmdir "$scratch"
}
trap clean_tests EXIT
for test in check-dot check-q3 check-rms check-layout check-transform; do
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
unset FUSED RESIDUAL FORCE_FLOAT CHECK_FLOAT TQ1_BATCH_TEST TQ1_TAIL_TEST
export MAX_N=8 GGML_METAL_TQ1_POPCOUNT=1 GGML_METAL_TQ1_VERIFY=1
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
model="$V/../model/loyal-6gb.gguf"
if [ -f "$model" ]; then
    run_case kernel_mul_mv_packed_q3_K "$scratch/check-q3" "$model"
else
    run_case kernel_mul_mv_packed_q3_K "$scratch/check-q3"
fi
if grep -q -F 'inline void tq1_unpack_five(' ggml/src/ggml-metal/kernels/mul_mv.metal; then
    /usr/bin/python3 "$V/check-five.py"
elif grep -q -F 'simd_shuffle(q - (q >> 31)' ggml/src/ggml-metal/kernels/mul_mv.metal; then
    /usr/bin/python3 "$V/check-ones.py"
else
    /usr/bin/python3 "$V/check-masks.py"
fi

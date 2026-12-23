#include "common.h"
#include "dequantize.h"

// Q1_0 dot product: dot = d * (2 * Σ(yl[i] where bit=1) - sumy)
inline float block_q_n_dot_y(device const block_q1_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + il / 8;
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];

    float acc = 0.0f;

    acc += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc += select(0.0f, yl[ 1], bool(b0 & 0x02));
    acc += select(0.0f, yl[ 2], bool(b0 & 0x04));
    acc += select(0.0f, yl[ 3], bool(b0 & 0x08));
    acc += select(0.0f, yl[ 4], bool(b0 & 0x10));
    acc += select(0.0f, yl[ 5], bool(b0 & 0x20));
    acc += select(0.0f, yl[ 6], bool(b0 & 0x40));
    acc += select(0.0f, yl[ 7], bool(b0 & 0x80));

    acc += select(0.0f, yl[ 8], bool(b1 & 0x01));
    acc += select(0.0f, yl[ 9], bool(b1 & 0x02));
    acc += select(0.0f, yl[10], bool(b1 & 0x04));
    acc += select(0.0f, yl[11], bool(b1 & 0x08));
    acc += select(0.0f, yl[12], bool(b1 & 0x10));
    acc += select(0.0f, yl[13], bool(b1 & 0x20));
    acc += select(0.0f, yl[14], bool(b1 & 0x40));
    acc += select(0.0f, yl[15], bool(b1 & 0x80));

    return qb_curr->d * (2.0f * acc - sumy);
}

// Q2_0 dot: d * (sum_lo(y) + 2*sum_hi(y) - sumy) via per-bit conditional adds
inline float block_q_n_dot_y(device const block_q2_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + (il / 4);
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];
    const uint8_t b2 = qs[2];
    const uint8_t b3 = qs[3];

    // Accumulate where low bit is set (bits 0,2,4,6 of each byte)
    float acc_lo = 0.0f;
    acc_lo += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc_lo += select(0.0f, yl[ 1], bool(b0 & 0x04));
    acc_lo += select(0.0f, yl[ 2], bool(b0 & 0x10));
    acc_lo += select(0.0f, yl[ 3], bool(b0 & 0x40));
    acc_lo += select(0.0f, yl[ 4], bool(b1 & 0x01));
    acc_lo += select(0.0f, yl[ 5], bool(b1 & 0x04));
    acc_lo += select(0.0f, yl[ 6], bool(b1 & 0x10));
    acc_lo += select(0.0f, yl[ 7], bool(b1 & 0x40));
    acc_lo += select(0.0f, yl[ 8], bool(b2 & 0x01));
    acc_lo += select(0.0f, yl[ 9], bool(b2 & 0x04));
    acc_lo += select(0.0f, yl[10], bool(b2 & 0x10));
    acc_lo += select(0.0f, yl[11], bool(b2 & 0x40));
    acc_lo += select(0.0f, yl[12], bool(b3 & 0x01));
    acc_lo += select(0.0f, yl[13], bool(b3 & 0x04));
    acc_lo += select(0.0f, yl[14], bool(b3 & 0x10));
    acc_lo += select(0.0f, yl[15], bool(b3 & 0x40));

    // Accumulate where high bit is set (bits 1,3,5,7 of each byte)
    float acc_hi = 0.0f;
    acc_hi += select(0.0f, yl[ 0], bool(b0 & 0x02));
    acc_hi += select(0.0f, yl[ 1], bool(b0 & 0x08));
    acc_hi += select(0.0f, yl[ 2], bool(b0 & 0x20));
    acc_hi += select(0.0f, yl[ 3], bool(b0 & 0x80));
    acc_hi += select(0.0f, yl[ 4], bool(b1 & 0x02));
    acc_hi += select(0.0f, yl[ 5], bool(b1 & 0x08));
    acc_hi += select(0.0f, yl[ 6], bool(b1 & 0x20));
    acc_hi += select(0.0f, yl[ 7], bool(b1 & 0x80));
    acc_hi += select(0.0f, yl[ 8], bool(b2 & 0x02));
    acc_hi += select(0.0f, yl[ 9], bool(b2 & 0x08));
    acc_hi += select(0.0f, yl[10], bool(b2 & 0x20));
    acc_hi += select(0.0f, yl[11], bool(b2 & 0x80));
    acc_hi += select(0.0f, yl[12], bool(b3 & 0x02));
    acc_hi += select(0.0f, yl[13], bool(b3 & 0x08));
    acc_hi += select(0.0f, yl[14], bool(b3 & 0x20));
    acc_hi += select(0.0f, yl[15], bool(b3 & 0x80));

    return qb_curr->d * (acc_lo + 2.0f * acc_hi - sumy);
}

// function for calculate inner product between half a q4_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 1 + il/2);

    for (int i = 0; i < 8; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (sumy * -8.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q4_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 2 + il/2);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

// function for calculate inner product between half a q5_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 3 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (sumy * -16.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q5_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_1/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 4 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

template<short NR0>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);

        if (tiisg == 0 && sgitg == 0) {
            dst_f32[r0 + row] = tot;
        }
    }
}

constant short FC_mul_mv_nsg   [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_nxpsg [[function_constant(FC_MUL_MV + 1)]];
constant short FC_mul_mv_ne12  [[function_constant(FC_MUL_MV + 2)]];
constant short FC_mul_mv_r2    [[function_constant(FC_MUL_MV + 3)]];
constant short FC_mul_mv_r3    [[function_constant(FC_MUL_MV + 4)]];
constant bool  FC_mul_mv_split [[function_constant(FC_MUL_MV + 5)]];

template<typename block_q_type, short NR0, typename args_t>
void mul_vec_q_n_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 16;

    const int nb = args.ne00/QK4_0;

    const int r0 = (tgpig.x*NSG + sgitg)*NR0;
  //const int r0 =  tgpig.x*NR0;
    const int r1 =  tgpig.y;
    const int im =  tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q_type * x = (device const block_q_type *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q_type * ax[NR0];
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q_type *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = {0.f};

    const short ix = (tiisg/(NW/NQ));
    const short il = (tiisg%(NW/NQ))*8;

    //const int ib0 = sgitg*NQ + ix;
    const int ib0 = ix;

    float yl[16]; // src1 vector cache

    //device const float * yb = y + ix*QK4_0 + il;
    device const float * yb = y + ib0*QK4_0 + il;

    // each thread in a SIMD group deals with half a block.
    //for (int ib = ib0; ib < nb; ib += NSG*NQ) {
    for (int ib = ib0; ib < nb; ib += NQ) {
        float sumy[2] = { 0.f, 0.f };

        FOR_UNROLL (short i = 0; i < 8; i += 2) {
            sumy[0]  += yb[i +  0] + yb[i +  1];
            yl[i + 0] = yb[i +  0];
            yl[i + 1] = yb[i +  1]/256.f;

            sumy[1]  += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16]/16.f;
            yl[i + 9] = yb[i + 17]/4096.f;
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy[0] + sumy[1], yl, il);
        }

        yb += QK4_0 * 16;
        //yb += NSG*NQ*QK4_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    //helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);

    for (int row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q1_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK1_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q1_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q1_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    const short ix = (tiisg/8);
    const short il = (tiisg%8)*16;

    device const float * yb = y + ix*QK1_0 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/8) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK1_0 * (N_SIMDWIDTH/8);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q1_0_f32")]]
kernel void kernel_mul_mv_q1_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK2_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q2_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    // group 64: 4 sub-blocks of 16 weights per Q2_0 block
    const short ix = (tiisg/4);
    const short il = (tiisg%4)*16;

    device const float * yb = y + ix*QK2_0 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/4) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK2_0 * (N_SIMDWIDTH/4);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q2_0_f32")]]
kernel void kernel_mul_mv_q2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
     mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q8_0 * x = (device const block_q8_0 *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    // each thread in a SIMD group deals with NQ quants at a time
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

[[host_name("kernel_mul_mv_q8_0_f32")]]
kernel void kernel_mul_mv_q8_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// mat-vec kernel processing in chunks of float4
// chpb - chunks per quantization block
template<short r1ptg, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_mul_mv_ext_q4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4; // chunks per thread

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4 * y4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb; // current chunk index

    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] += dot(lx[ch], y4[ir1][ch*nxpsg]);
            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }

    // reduce only the threads in each row
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// mat-vec kernel processing in chunks of float4x4
template<short r1ptg, typename q_t, short chpb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &) >
void kernel_mul_mv_ext_q4x4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 1;

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4x4 * y4x4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4x4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4x4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4x4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb;

    for (int ich = tx; 16*ich < args.ne00; ich += chpt*nxpsg) {
        float4x4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4x4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] +=
                    dot(lx[ch][0], y4x4[ir1][ch*nxpsg][0]) +
                    dot(lx[ch][1], y4x4[ir1][ch*nxpsg][1]) +
                    dot(lx[ch][2], y4x4[ir1][ch*nxpsg][2]) +
                    dot(lx[ch][3], y4x4[ir1][ch*nxpsg][3]);

            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4x4[ir1] += chpt*nxpsg;
        }
    }

    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// dispatchers needed for compile-time nxpsg
// epb - elements per quantization block
template<short r1ptg, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_mul_mv_ext_q4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4_f32_impl<r1ptg, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

template<short r1ptg, typename q_t, short epb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &)>
kernel void kernel_mul_mv_ext_q4x4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4x4_f32_impl<r1ptg, q_t, epb/16, deq_t4x4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q4_f32_disp  <2, block_q8_0, 32,  dequantize_q8_0_t4>) mul_mv_ext_q4_f32_t;
typedef decltype(kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>)    mul_mv_ext_q4x4_f32_t;

template [[host_name("kernel_mul_mv_ext_f32_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, float4,       4,  dequantize_f32_t4>;

template [[host_name("kernel_mul_mv_ext_f16_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, half4,        4,  dequantize_f16_t4>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, bfloat4,      4,  dequantize_bf16_t4>;
#endif

template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q1_0,   128, dequantize_q1_0_t4>;

template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q2_0,    64, dequantize_q2_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_0,   32, dequantize_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_1,   32, dequantize_q4_1_t4>;

template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_0,   32, dequantize_q5_0_t4>;

template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_1,   32, dequantize_q5_1_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q8_0,   32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_mxfp4,  32, dequantize_mxfp4_t4>;

template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_nvfp4,  64, dequantize_nvfp4_t4>;

template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_iq4_nl, 32, dequantize_iq4_nl_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q4_K, 256, dequantize_q4_K>;

template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q5_K, 256, dequantize_q5_K>;

template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q6_K, 256, dequantize_q6_K>;

template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q2_K, 256, dequantize_q2_K>;

template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q3_K, 256, dequantize_q3_K>;

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const T0 * x = (device const T0 *) (src0 + offset0);
    device const T1 * y = (device const T1 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0 * ax [NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const T0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T1 yl[NF];

    device const T1 * yb = y + (ib0*NB + il*NF);

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T0 * xb = ax[row] + (ib*NB + il*NF);

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += xb[i] * yl[i];
            }

            sumf[row] += sumq;
        }

        yb += NSG*NF*NW;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t<half, half>) mul_mv_t_t;

template [[host_name("kernel_mul_mv_f32_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<float, float>;
template [[host_name("kernel_mul_mv_f16_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16")]] kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<float,  bfloat>;
#endif

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_4_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    using T04 = typename value_type_4<T0>::type;
    using T14 = typename value_type_4<T1>::type;

    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const T1  * y  = (device const T1  *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T14 yl4[NF4];

    device const T14 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_4_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_4_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_4_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_4_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4<half, half>) mul_mv_t_t_4;

template [[host_name("kernel_mul_mv_f32_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float,  bfloat>;
#endif

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_short_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg) {
    const int n0 = args.nr0;
    const int n1 = 32/n0;

    const int r0 = tgpig.x*n0 + tiisg%n0;
    const int r1 = tgpig.y*n1 + tiisg/n0;
    const int im = tgpig.z;

    if (tiisg >= n0*n1 || r0 >= args.ne01 || r1 >= args.ne11) {
        return;
    }

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

    device const T0 * x = (device const T0 *) (src0 + offset0);

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1;

    const uint64_t offset1 = r1*args.nb11 + (i12   )*args.nb12 + (i13   )*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    float res = 0.0f;

    for (int i = 0; i < args.ne00; ++i) {
        res += (float) x[i] * (float) y[i];
    }

    dst_f32[(uint64_t)r1*args.ne0 + r0] = res;
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_short(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    kernel_mul_mv_t_t_short_impl<T0, T1, constant ggml_metal_kargs_mul_mv &>(
        args,
        src0,
        src1,
        dst,
        tgpig,
        tiisg);
}

typedef decltype(kernel_mul_mv_t_t_short<half, half>) mul_mv_t_t_short_t;

template [[host_name("kernel_mul_mv_f32_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float,  bfloat>;
#endif

template<int nr0, typename args_t>
void kernel_mul_mv_q2_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q2_K * x = (device const block_q2_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3
    const short is = (8*ir)/16;// 0 or 1

    device const float * y4 = y + ix * QK_K + 128 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+32]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+64]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+96]; sumy[3] += yl[i+24];
        }

        device const uint8_t  * sc = (device const uint8_t  *)x[ib].scales + 8*iq + is;
        device const uint16_t * qs = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            for (int i = 0; i < 8; i += 2) {
                acc1[0] += yl[i+ 0] * (qs[i/2] & 0x0003);
                acc2[0] += yl[i+ 1] * (qs[i/2] & 0x0300);
                acc1[1] += yl[i+ 8] * (qs[i/2] & 0x000c);
                acc2[1] += yl[i+ 9] * (qs[i/2] & 0x0c00);
                acc1[2] += yl[i+16] * (qs[i/2] & 0x0030);
                acc2[2] += yl[i+17] * (qs[i/2] & 0x3000);
                acc1[3] += yl[i+24] * (qs[i/2] & 0x00c0);
                acc2[3] += yl[i+25] * (qs[i/2] & 0xc000);
            }
            float dall = dh[0];
            float dmin = dh[1] * 1.f/16.f;
            sumf[row] += dall * ((acc1[0] + 1.f/256.f * acc2[0]) * (sc[0] & 0xF) * 1.f/ 1.f +
                                 (acc1[1] + 1.f/256.f * acc2[1]) * (sc[2] & 0xF) * 1.f/ 4.f +
                                 (acc1[2] + 1.f/256.f * acc2[2]) * (sc[4] & 0xF) * 1.f/16.f +
                                 (acc1[3] + 1.f/256.f * acc2[3]) * (sc[6] & 0xF) * 1.f/64.f) -
                         dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) + sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

            qs += args.nb01/2;
            sc += args.nb01;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q2_K_f32")]]
kernel void kernel_mul_mv_q2_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_K_f32_impl<N_R0_Q2_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q3_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q3_K * x = (device const block_q3_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float yl[32];

    //const uint16_t kmask1 = 0x3030;
    //const uint16_t kmask2 = 0x0f0f;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short ip  = tid/4;          // 0 or 1
    const short il  = 2*((tid%4)/2);  // 0 or 2
    const short ir  = tid%2;
    const short l0  = 8*ir;

    // One would think that the Metal compiler would figure out that ip and il can only have
    // 4 possible states, and optimize accordingly. Well, no. It needs help, and we do it
    // with these two tales.
    //
    // Possible masks for the high bit
    const ushort4 mm[4] = {{0x0001, 0x0100, 0x0002, 0x0200},  // ip = 0, il = 0
                           {0x0004, 0x0400, 0x0008, 0x0800},  // ip = 0, il = 2
                           {0x0010, 0x1000, 0x0020, 0x2000},  // ip = 1, il = 0
                           {0x0040, 0x4000, 0x0080, 0x8000}}; // ip = 1, il = 2

    // Possible masks for the low 2 bits
    const int4 qm[2] = {{0x0003, 0x0300, 0x000c, 0x0c00}, {0x0030, 0x3000, 0x00c0, 0xc000}};

    const ushort4 hm = mm[2*ip + il/2];

    const short shift = 2*il;

    const float v1 = il == 0 ? 4.f : 64.f;
    const float v2 = 4.f * v1;

    const uint16_t s_shift1 = 4*ip;
    const uint16_t s_shift2 = s_shift1 + il;

    const short q_offset = 32*ip + l0;
    const short y_offset = 128*ip + 32*il + l0;

    device const float * y1 = yy + ix*QK_K + y_offset;

    uint32_t scales32, aux32;
    thread uint16_t * scales16 = (thread uint16_t *)&scales32;
    thread const int8_t * scales = (thread const int8_t *)&scales32;

    float sumf1[nr0] = {0.f};
    float sumf2[nr0] = {0.f};

    for (int i = ix; i < nb; i += 4) {
        for (short l = 0; l < 8; ++l) {
            yl[l+ 0] = y1[l+ 0];
            yl[l+ 8] = y1[l+16];
            yl[l+16] = y1[l+32];
            yl[l+24] = y1[l+48];
        }

        device const uint16_t * q = (device const uint16_t *)(x[i].qs + q_offset);
        device const uint16_t * h = (device const uint16_t *)(x[i].hmask + l0);
        device const uint16_t * a = (device const uint16_t *)(x[i].scales);
        device const half * dh = &x[i].d;

        for (short row = 0; row < nr0; ++row) {
            const float d_all = (float)dh[0];

            scales16[0] = a[4];
            scales16[1] = a[5];
            aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030;
            scales16[0] = a[il+0];
            scales16[1] = a[il+1];
            scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0f) | aux32;

            float s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2];
                s1 += yl[l+0] * (qs & qm[il/2][0]);
                s2 += yl[l+1] * (qs & qm[il/2][1]);
                s3 += ((h[l/2] & hm[0]) ? 0.f : yl[l+0]) + ((h[l/2] & hm[1]) ? 0.f : yl[l+1]);
                s4 += yl[l+16] * (qs & qm[il/2][2]);
                s5 += yl[l+17] * (qs & qm[il/2][3]);
                s6 += ((h[l/2] & hm[2]) ? 0.f : yl[l+16]) + ((h[l/2] & hm[3]) ? 0.f : yl[l+17]);
            }
            float d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            float d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[0] - 32);
            sumf2[row] += d2 * (scales[2] - 32);

            s1 = s2 = s3 = s4 = s5 = s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2+8];
                s1 += yl[l+8] * (qs & qm[il/2][0]);
                s2 += yl[l+9] * (qs & qm[il/2][1]);
                s3 += ((h[l/2+8] & hm[0]) ? 0.f : yl[l+8]) + ((h[l/2+8] & hm[1]) ? 0.f : yl[l+9]);
                s4 += yl[l+24] * (qs & qm[il/2][2]);
                s5 += yl[l+25] * (qs & qm[il/2][3]);
                s6 += ((h[l/2+8] & hm[2]) ? 0.f : yl[l+24]) + ((h[l/2+8] & hm[3]) ? 0.f : yl[l+25]);
            }
            d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[1] - 32);
            sumf2[row] += d2 * (scales[3] - 32);

            q  += args.nb01/2;
            h  += args.nb01/2;
            a  += args.nb01/2;
            dh += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    for (int row = 0; row < nr0; ++row) {
        const float sumf = (sumf1[row] + 0.25f * sumf2[row]) / (1 << shift);
        sumf1[row] = simd_sum(sumf);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    if (tiisg == 0) {
        for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
            dst_f32[first_row + row] = sumf1[row];
        }
    }
}

[[host_name("kernel_mul_mv_q3_K_f32")]]
kernel void kernel_mul_mv_q3_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q3_K_f32_impl<N_R0_Q3_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[16];
    float yh[16];

    float sumf[nr0]={0.f};

    device const float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};

        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }

        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;
        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            device const uint16_t * q2 = q1 + 32;

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }

            sumf[row] += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01/2;
            sc += args.nb01/2;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q4_K_f32")]]
kernel void kernel_mul_mv_q4_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q4_K_f32_impl<N_R0_Q4_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q5_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q5_K * x = (device const block_q5_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0]={0.f};

    float yl[16], yh[16];

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short iq  = tid/4;
    const short ir  = tid%4;

    const short l0 = 8*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    const uint8_t hm1 = 1u << (2*iq);
    const uint8_t hm2 = hm1 << 1;
    const uint8_t hm3 = hm1 << 4;
    const uint8_t hm4 = hm2 << 4;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const float * y1 = yy + ix*QK_K + y_offset;

    for (int i = ix; i < nb; i += 4) {
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const half * dh = &x[i].d;
        device const uint16_t * a = (device const uint16_t *)x[i].scales + iq;

        device const float * y2 = y1 + 128;
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short l = 0; l < 8; ++l) {
            yl[l+0] = y1[l+ 0]; sumy[0] += yl[l+0];
            yl[l+8] = y1[l+32]; sumy[1] += yl[l+8];
            yh[l+0] = y2[l+ 0]; sumy[2] += yh[l+0];
            yh[l+8] = y2[l+32]; sumy[3] += yh[l+8];
        }

        for (short row = 0; row < nr0; ++row) {
            device const uint8_t * q2 = q1 + 64;

            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

            float4 acc1 = {0.f};
            float4 acc2 = {0.f};
            FOR_UNROLL (short l = 0; l < 8; ++l) {
                uint8_t h = qh[l];
                acc1[0] += yl[l+0] * (q1[l] & 0x0F);
                acc1[1] += yl[l+8] * (q1[l] & 0xF0);
                acc1[2] += yh[l+0] * (q2[l] & 0x0F);
                acc1[3] += yh[l+8] * (q2[l] & 0xF0);
                acc2[0] += h & hm1 ? yl[l+0] : 0.f;
                acc2[1] += h & hm2 ? yl[l+8] : 0.f;
                acc2[2] += h & hm3 ? yh[l+0] : 0.f;
                acc2[3] += h & hm4 ? yh[l+8] : 0.f;
            }

            sumf[row] += dh[0] * (sc8[0] * (acc1[0]      + 16.f*acc2[0]) +
                                  sc8[1] * (acc1[1]/16.f + 16.f*acc2[1]) +
                                  sc8[4] * (acc1[2]      + 16.f*acc2[2]) +
                                  sc8[5] * (acc1[3]/16.f + 16.f*acc2[3])) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01;
            qh += args.nb01;
            dh += args.nb01/2;
            a  += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q5_K_f32")]]
kernel void kernel_mul_mv_q5_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_impl<N_R0_Q5_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q6_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q6_K * x = (device const block_q6_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0] = { 0.f };

    float yl[16];

    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;         // 0 or 1
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i = ix; i < nb; i += 2) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        device const float * y = yy + i * QK_K + y_offset;

        for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        for (short row = 0; row < nr0; ++row) {
            float4 sums = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }

            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);

            q1 += args.nb01;
            q2 += args.nb01;
            qh += args.nb01;
            sc += args.nb01;
            dh += args.nb01/2;
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q6_K_f32")]]
kernel void kernel_mul_mv_q6_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_impl<N_R0_Q6_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// ======================= "True" 2-bit

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xxs * x = (device const block_iq2_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xxs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            device const uint8_t * aux8 = (device const uint8_t *)q2;
            const uint32_t aux32 = q2[2] | (q2[3] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float sum = 0;
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + aux8[l]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 8; ++j) {
                    sum += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * sum;

            dh += args.nb01/2;
            q2 += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xxs_f32")]]
kernel void kernel_mul_mv_iq2_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_iq2_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xs * x = (device const block_iq2_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 512);
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const uint8_t  * sc = xr->scales + ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const uint8_t ls1 = sc[0] & 0xf;
            const uint8_t ls2 = sc[0] >>  4;
            const float d1 = db * (0.5f + ls1);
            const float d2 = db * (0.5f + ls2);

            float sum1 = 0, sum2 = 0;
            for (short l = 0; l < 2; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum1 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            for (short l = 2; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum2 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d1 * sum1 + d2 * sum2;

            dh += args.nb01/2;
            q2 += args.nb01/2;
            sc += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xs_f32")]]
kernel void kernel_mul_mv_iq2_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// FC_mul_mv_split: for nb32 < 32 (nb32 divides 32), 32/nb32 threads share each chunk and each takes a slice of the rows
template<int nr0, typename args_t>
void kernel_mul_mv_iq3_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_xxs * x = (device const block_iq3_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_xxs * xr = x + ibl;
        device const uint8_t  * q3 = xr->qs + 8 * ib;
        device const uint16_t * gas = (device const uint16_t *)(xr->qs + QK_K/4) + 2 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const uint32_t aux32 = gas[0] | (gas[1] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + q3[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + q3[2*l+1]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh  += args.nb01/2;
            q3  += args.nb01;
            gas += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.5f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_xxs_f32")]]
kernel void kernel_mul_mv_iq3_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq3_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_s * x = (device const block_iq3_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *) shmem;
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3s_grid[pos + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 8 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + (ib/2);
        device const uint8_t * signs = xr->signs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const float d = db * (1 + 2*((sc[0] >> 4*(ib%2)) & 0xf));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint32_t * table1 = qh[0] & kmask_iq2xs[2*l+0] ? svalues + 256 : svalues;
                const threadgroup uint32_t * table2 = qh[0] & kmask_iq2xs[2*l+1] ? svalues + 256 : svalues;
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(table1 + qs[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(table2 + qs[2*l+1]);
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * select(1, -1, signs[l] & kmask_iq2xs[j+0]);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * select(1, -1, signs[l] & kmask_iq2xs[j+4]);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_s_f32")]]
kernel void kernel_mul_mv_iq3_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_s * x = (device const block_iq2_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    //threadgroup uint64_t * svalues = (threadgroup uint64_t *) shmem;
    //{
    //    int nval = 32;
    //    int pos  = (32*sgitg + tiisg)*nval;
    //    for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2s_grid[pos + i];
    //    threadgroup_barrier(mem_flags::mem_threadgroup);
    //}

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 4 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + ib;
        device const uint8_t * signs = qs + QK_K/8;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const float d1 = db * (0.5f + (sc[0] & 0xf));
            const float d2 = db * (0.5f + (sc[0] >>  4));

            float2 sum = {0};
            for (short l = 0; l < 2; ++l) {
                //const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                //const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                constant uint8_t * grid1 = (constant uint8_t *)(iq2s_grid + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                constant uint8_t * grid2 = (constant uint8_t *)(iq2s_grid + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                for (short j = 0; j < 8; ++j) {
                    sum[0] += yl[8*l + j +  0] * grid1[j] * select(1, -1, signs[l+0] & kmask_iq2xs[j]);
                    sum[1] += yl[8*l + j + 16] * grid2[j] * select(1, -1, signs[l+2] & kmask_iq2xs[j]);
                }
            }
            sumf[row] += d1 * sum[0] + d2 * sum[1];

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_s_f32")]]
kernel void kernel_mul_mv_iq2_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_s * x = (device const block_iq1_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float sumy = 0;
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
            sumy += yl[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_s * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint16_t * qh = xr->qh + ib;
        device const half     * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 5) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[0] << 2) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[0] >> 1) & 0x700)));

            float sum = 0;
            for (short j = 0; j < 4; ++j) {
                sum += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                     + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4)
                     + yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                     + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            sumf[row] += (float)dh[0] * (sum + sumy * (qh[0] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA)) * (2*((qh[0] >> 12) & 7) + 1);

            dh += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq1_s_f32")]]
kernel void kernel_mul_mv_iq1_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_m_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_m * x = (device const block_iq1_m *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    iq1m_scale_t scale;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float4 sumy = {0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+ 8]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+16]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+24]; sumy[3] += yl[i+24];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_m * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint8_t  * qh = xr->qh + 2 * ib;
        device const uint16_t * sc = (device const uint16_t *)xr->scales;

        for (short row = row0; row < row1; row++) {
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 4) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[1] << 8) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[1] << 4) & 0x700)));

            float2 sum = {0.f};
            for (short j = 0; j < 4; ++j) {
                sum[0] += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                        + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4);
                sum[1] += yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                        + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            const float delta1 = sumy[0] * (qh[0] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[1] * (qh[0] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
            const float delta2 = sumy[2] * (qh[1] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[3] * (qh[1] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);

            sumf[row] += (float)scale.f16 * ((sum[0] + delta1) * (2*((sc[ib/2] >> (6*(ib%2)+0)) & 7) + 1) +
                                             (sum[1] + delta2) * (2*((sc[ib/2] >> (6*(ib%2)+3)) & 7) + 1));

            sc += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_m_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq1_m_f32")]]
kernel void kernel_mul_mv_iq1_m_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_m_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_nl_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_nl * x = (device const block_iq4_nl *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK4_NL;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK4_NL + it*8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; row++) {
            device const block_iq4_nl & xb = x[row*ns01 + ib];
            device const uint16_t * q4 = (device const uint16_t *)(xb.qs + 8*it);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = q4[0] | (q4[1] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = q4[2] | (q4[3] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            sumf[row] += (float)xb.d * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 16 * QK4_NL;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_nl_f32")]]
kernel void kernel_mul_mv_iq4_nl_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_impl<N_R0_IQ4_NL, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_xs * x = (device const block_iq4_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK_K;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/16;  // 0 or 1
    const short it = tiisg%16;  // 0...15
    const short ib = it/2;
    const short il = it%2;

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix * QK_K + ib * 32 + il * 8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ibl = ix; ibl < nb && ibl < ns01; ibl += 2) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; ++row) {
            device const block_iq4_xs & xb = x[row*ns01 + ibl];
            device const uint32_t * q4 = (device const uint32_t *)(xb.qs + 16*ib + 8*il);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = (q4[0]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[0] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = (q4[1]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[1] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
            sumf[row] += (float)xb.d * ls * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 2 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_xs_f32")]]
kernel void kernel_mul_mv_iq4_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_xs_f32_impl<N_R0_IQ4_XS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// decode the E2M1 value in the low nibble of n, scaled by 2^-14, without a lookup table: the 3 magnitude bits
// land in the fp16 exponent/mantissa (e=0 gives the 0.5 subnormal). same decode as MLX's fp4_e2m1
static inline half e2m1_dq1(uint32_t n) {
    const half c = as_type<half>(ushort((n & 7) << 9));
    return (n & 8) ? -c : c;
}

// low / high nibbles of the 4 bytes of w, in byte order, scaled by 2^-14
static inline float4 e2m1_lo4(uint32_t w) {
    return float4(e2m1_dq1(w), e2m1_dq1(w >> 8), e2m1_dq1(w >> 16), e2m1_dq1(w >> 24));
}

static inline float4 e2m1_hi4(uint32_t w) {
    return float4(e2m1_dq1(w >> 4), e2m1_dq1(w >> 12), e2m1_dq1(w >> 20), e2m1_dq1(w >> 28));
}

template<int NR0, typename args_t>
void kernel_mul_mv_mxfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_mxfp4 * x = (device const block_mxfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_MXFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_MXFP4 + it*8;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_mxfp4 & xb = x[row*ns01 + ib];
            device const uint8_t     * q2 = (device const uint8_t *)(xb.qs + 8*it);

            // blocks are 17 bytes, so the 8 quant bytes are only byte aligned: read the aligned words that cover them
            // and funnel-shift. the third word is read only when needed so no word past the block end is touched
            device const uint32_t * pw = (device const uint32_t *)((ulong) q2 & ~3ul);
            const uint sh = ((uint)(ulong) q2 & 3u)*8;
            const uint32_t a = pw[0];
            const uint32_t b = pw[1];
            const uint32_t c = pw[sh ? 2 : 1];
            const uint32_t w0 = (a >> sh) | ((b << 1) << (31 - sh));
            const uint32_t w1 = (b >> sh) | ((c << 1) << (31 - sh));

            float4 acc1 = yl[0]*e2m1_lo4(w0);
            float4 acc2 = yl[1]*e2m1_hi4(w0);
            float4 acc3 = yl[2]*e2m1_lo4(w1);
            float4 acc4 = yl[3]*e2m1_hi4(w1);

            acc1 = (acc1 + acc3) + (acc2 + acc4);

            // 16384 undoes the 2^-14 of the decode
            sumf[row] += (e8m0_to_fp32(xb.e)*16384.0f) * ((acc1[0] + acc1[1]) + (acc1[2] + acc1[3]));
        }

        yb += 16 * QK_MXFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_mxfp4_f32")]]
kernel void kernel_mul_mv_mxfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// NVFP4: a 64-weight block holds four 16-weight sub-blocks, each scaled by its own UE4M3 value.
// a thread handles the two sub-blocks of one half of the block, so 16 blocks per loop iteration
template<int NR0, typename args_t>
void kernel_mul_mv_nvfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_nvfp4 * x = (device const block_nvfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_NVFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    float4 yl[8];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_NVFP4 + it*32;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[0];
        yl[1] = y4[2];
        yl[2] = y4[1];
        yl[3] = y4[3];
        yl[4] = y4[4];
        yl[5] = y4[6];
        yl[6] = y4[5];
        yl[7] = y4[7];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_nvfp4 & xb = x[row*ns01 + ib];

            // a block is 36 bytes, so its 16 quant bytes are 4-byte aligned and read as four words
            device const uint32_t * pw = (device const uint32_t *)(xb.qs + 16*it);

            const uint32_t w0 = pw[0];
            const uint32_t w1 = pw[1];
            const uint32_t w2 = pw[2];
            const uint32_t w3 = pw[3];

            float4 acc1 = yl[0]*e2m1_lo4(w0);
            float4 acc2 = yl[1]*e2m1_hi4(w0);
            float4 acc3 = yl[2]*e2m1_lo4(w1);
            float4 acc4 = yl[3]*e2m1_hi4(w1);

            float4 acc5 = yl[4]*e2m1_lo4(w2);
            float4 acc6 = yl[5]*e2m1_hi4(w2);
            float4 acc7 = yl[6]*e2m1_lo4(w3);
            float4 acc8 = yl[7]*e2m1_hi4(w3);

            acc1 = (acc1 + acc3) + (acc2 + acc4);
            acc5 = (acc5 + acc7) + (acc6 + acc8);

            // 16384 undoes the 2^-14 of the decode
            sumf[row] += ue4m3_to_fp32(xb.d[2*it + 0])*16384.0f*((acc1[0] + acc1[1]) + (acc1[2] + acc1[3])) +
                         ue4m3_to_fp32(xb.d[2*it + 1])*16384.0f*((acc5[0] + acc5[1]) + (acc5[2] + acc5[3]));
        }

        yb += 16 * QK_NVFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_nvfp4_f32")]]
kernel void kernel_mul_mv_nvfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_nvfp4_f32_impl<N_R0_NVFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// A sixteen-value subblock fits three 16-bit words. The high bits hold its last three-bit value.
kernel void kernel_q3_K_pack_weights(
        device const block_q3_K * x,
        device ushort * dst,
        constant uint2 & shape,
        uint i [[thread_position_in_grid]]) {
    const uint count = shape.x;
    const uint rows  = shape.y;
    const uint nb    = count/rows;
    const uint ib    = i/16;
    if (ib >= count) {
        return;
    }
    const ushort l = i%16;
    // Block-major order keeps adjacent rows beside each other for both kernels.
    const uint bi  = (ib%nb)*rows + ib/nb;
    const uint idx = bi*16 + l;
    device const block_q3_K & b = x[ib];
    const ushort s = ((b.scales[l%8] >> (4*(l/8))) & 15) | (((b.scales[8 + l%4] >> (2*(l/4))) & 3) << 4);
    ((device char *) (dst + 48*count))[idx] = (char) (int(s) - 32);
    if (l == 0) {
        ((device half *) (dst + 56*count))[bi] = b.d;
    }

    ushort codes[16];
    FOR_UNROLL (short j = 0; j < 16; ++j) {
        const ushort p = 16*l + j;
        const ushort lo = (b.qs[32*(p/128) + p%32] >> (2*((p/32)%4))) & 3;
        const ushort hi = (b.hmask[p%32] >> (p/32)) & 1;
        codes[j] = lo | (hi << 2);
    }
    FOR_UNROLL (short part = 0; part < 3; ++part) {
        ushort v = ((codes[15] >> part) & 1) << 15;
        FOR_UNROLL (short j = 0; j < 5; ++j) {
            v |= codes[5*part + j] << (3*j);
        }
        if (part < 2) {
            dst[2*idx + part] = v;
        } else {
            dst[32*count + idx] = v;
        }
    }
}

// The bit-prefill path can request several sets of logits. Two vector
// reductions share each packed weight. Keep the single-token sum order.
template<ushort cols>
kernel void kernel_mul_mv_packed_q3_K_impl(
        device const ushort * data,
        device const float * y,
        device float * out,
        constant uint4 & shape,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short nr = cols == 1 ? 5 : 10;
    const uint nb = shape.x;
    const uint first = (group.x*2 + sg)*nr;
    if (first >= shape.y) {
        return;
    }
    const uint count = shape.y*nb;
    device const char * scales = (device const char *) (data + 48*count);
    device const half * deltas = (device const half *) (data + 56*count);
    const uint col = lane%16;
    const uint pos = group.y*cols;
    float sum[nr][cols] = {};
    for (uint ib = lane/16; ib < nb; ib += 2) {
        float v[cols][16];
        float bias[cols] = {};
        FOR_UNROLL (short c = 0; c < cols; ++c) {
            const uint token = cols == 1 ? 0 : min(pos + c, shape.z - 1);
            device const float * yp = y + (token*nb + ib)*256 + col*16;
            FOR_UNROLL (short j = 0; j < 16; ++j) {
                v[c][j] = yp[j];
                bias[c] -= 4.0f*v[c][j];
            }
            FOR_UNROLL (short j = 0; j < 15; ++j) {
                v[c][j] *= 1.0f/float(1u << (3*(j%5)));
            }
        }
        FOR_UNROLL (short r = 0; r < nr; ++r) {
            const uint bi = ib*shape.y + first + r;
            const uint idx = bi*16 + col;
            const float d = float(scales[idx])*float(deltas[bi]);
            FOR_UNROLL (short c = 0; c < cols; ++c) {
                float acc = bias[c];
                FOR_UNROLL (short part = 0; part < 3; ++part) {
                    const ushort val = part < 2 ? data[2*idx + part] : data[32*count + idx];
                    FOR_UNROLL (short j = 0; j < 5; ++j) {
                        acc += float(val & (7u << (3*j)))*v[c][5*part + j];
                    }
                    acc += float(val & 32768u)*(v[c][15]*float(1u << part)*(1.0f/32768));
                }
                sum[r][c] += acc*d;
            }
        }
    }
    FOR_UNROLL (short r = 0; r < nr; ++r) {
        FOR_UNROLL (short c = 0; c < cols; ++c) {
            const float total = simd_sum(sum[r][c]);
            if (lane == 0 && pos + c < shape.z) {
                out[(pos + c)*shape.y + first + r] = total;
            }
        }
    }
}

typedef decltype(kernel_mul_mv_packed_q3_K_impl<1>) kernel_q3_vec_t;
template [[host_name("kernel_mul_mv_packed_q3_K")]]   kernel kernel_q3_vec_t kernel_mul_mv_packed_q3_K_impl<1>;
template [[host_name("kernel_mul_mv_packed_q3_K_2")]] kernel kernel_q3_vec_t kernel_mul_mv_packed_q3_K_impl<2>;

// The eight positions of a verification block use the same cache as single
// token decoding. Keep the accumulation order of the Q3_K Metal matrix kernel.
kernel void kernel_tq1_head_q3_K(
        device const ushort * data,
        device const float * y,
        device float * out,
        constant uint4 & shape,
        uint group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short nr  = 5;
    constexpr short nsg = 8;
    const uint nb = shape.x;
    const uint count = shape.y*nb;
    const uint first = group*8*nr;
    const ushort fm = ((lane/4) & 4) + ((lane/2)%4);
    const ushort fn = ((lane/4) & 2)*2 + (lane%2)*2;
    device const char * scales = (device const char *) (data + 48*count);
    device const half * deltas = (device const half *) (data + 56*count);
    const uint c0 = min(uint(fn), shape.z - 1);
    const uint c1 = min(uint(fn + 1), shape.z - 1);
    threadgroup float2 partials[nsg*nr*32];
    simdgroup_float8x8 sums[nr];
    FOR_UNROLL (short r = 0; r < nr; ++r) {
        sums[r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    for (uint g = sg; g < nb*4; g += nsg) {
        const uint offset = g*64 + fm*8;
        device const float * q0 = y + c0*nb*256 + offset;
        device const float * q1 = y + c1*nb*256 + offset;
        simdgroup_float8x8 b[8];
        FOR_UNROLL (short j = 0; j < 8; ++j) {
            b[j].thread_elements()[0] = q0[j];
            b[j].thread_elements()[1] = q1[j];
        }
        FOR_UNROLL (short r = 0; r < nr; ++r) {
            const uint bi = (g/4)*shape.y + first + r*8 + fm;
            const uint idx = 16*bi + (g%4)*4 + fn/2;
            const float d = float(scales[idx])*float(deltas[bi]);
            ushort qs[3];
            FOR_UNROLL (short u = 0; u < 3; ++u) {
                qs[u] = u < 2 ? data[2*idx + u] : data[32*count + idx];
            }
            const ushort tail = (qs[0] >> 15) | ((qs[1] >> 14) & 2) | ((qs[2] >> 13) & 4);
            float w[16];
            FOR_UNROLL (short j = 0; j < 15; ++j) {
                constexpr ushort mask = 7;
                const ushort shift = 3*(j%5);
                w[j] = d*float(qs[j/5] & (mask << shift))*(1.0f/(1 << shift)) - 4.0f*d;
            }
            w[15] = d*(float(tail) - 4.0f);
            FOR_UNROLL (short j = 0; j < 8; ++j) {
                simdgroup_float8x8 a;
                a.thread_elements()[0] = w[j];
                a.thread_elements()[1] = w[j + 8];
                simdgroup_multiply_accumulate(sums[r], a, b[j], sums[r]);
            }
        }
    }
    FOR_UNROLL (short r = 0; r < nr; ++r) {
        partials[(r*nsg + sg)*32 + lane] = float2(sums[r].thread_elements()[0], sums[r].thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < nr) {
        float2 sum = 0.0f;
        FOR_UNROLL (short i = 0; i < nsg; ++i) {
            sum += partials[(sg*nsg + i)*32 + lane];
        }
        const uint row = first + sg*8 + fm;
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            if (uint(fn + e) < shape.z) {
                out[(fn + e)*shape.y + row] = sum[e];
            }
        }
    }
}

// Form each 32-bit mask in the order 0,16,1,17,...,15,31. The bit-plane
// dot product uses the same permutation for both operands. In the matrix
// path the even and odd bits then directly give the first and second
// sixteen trits, in the original order used for floating-point accumulation.
inline ushort tq1_mask_lane(ushort lane) {
    return (lane >> 1) | ((lane & 1) << 4);
}

// A TQ1 block stores the first 160 trits in 32-byte planes, the next 80
// in 16-byte planes, and the last 16 in the four tail bytes. Read four
// digits at a time. Packed vectors preserve the two-byte GGUF alignment.
template<bool lookup>
inline uint tq1_pack_word(device const block_tq1_0 & b, ushort piece) {
    constexpr uint p3[5] = {1, 3, 9, 27, 81};
    const ushort offset = piece < 10 ? (piece%2)*16 : 32;
    device const packed_uchar4 * q = (device const packed_uchar4 *) (b.qs + offset);
    uint word = 0;
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        const uchar4 bytes = piece == 15 ? *((device const packed_uchar4 *) b.qh) : q[j];
        const uint power = p3[piece == 15 ? j : piece < 10 ? piece/2 : piece - 10];
        const uint4 t = (((uint4(bytes)*power) & 255u)*3u) >> 8;
        if (lookup) {
            const uint index = t.x + 3u*t.y + 9u*t.z + 27u*t.w;
            word |= index << (7*j);
        } else {
            word |= (t.x | (t.y << 2) | (t.z << 4) | (t.w << 6)) << (8*j);
        }
    }
    return word;
}

// Stage 32 groups of five rows, repeating the last real row for padding.
// One thread then packs each group's 32-channel slice into eight words.
kernel void kernel_tq1_pack_weights(
        device const block_tq1_0 * src,
        device uint * dst,
        constant uint2 & shape,
        uint batch [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint rows = shape.y;
    const uint nb = shape.x/rows;
    const uint groups = (rows + 4)/5;
    const uint count = nb*groups;
    threadgroup uint2 words[8][160];
    threadgroup half delta[160];
    if (tid < 160) {
        const uint g = batch*32 + tid%32;
        if (g < count) {
            const uint row = min(g%groups*5 + tid/32, rows - 1);
            device const block_tq1_0 & b = src[row*nb + g/groups];
            FOR_UNROLL (ushort j = 0; j < 8; ++j) {
                words[j][tid] = uint2(tq1_pack_word<false>(b, 2*j), tq1_pack_word<false>(b, 2*j + 1));
            }
            delta[tid] = b.d;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint group = batch*32 + tid/8;
    if (group >= count) {
        return;
    }
    const ushort sg = tid%8;
    uint m[5], n[5];
    half d[5];
    FOR_UNROLL (short r = 0; r < 5; ++r) {
        // Interleave channels 0..15 and 16..31 like tq1_mask_lane.
        // For digits 0, 1, 2 the low bit marks zero weights. Both bits
        // clear means a negative weight.
        const ushort pos = r*32 + tid/8;
        const uint2 v = words[sg][pos];
        constexpr uint even = 0x55555555u;
        const uint low  = (v.x & even) | ((v.y & even) << 1);
        const uint high = ((v.x >> 1) & even) | (v.y & ~even);
        m[r] = ~low;
        n[r] = ~(low | high);
        d[r] = delta[pos];
    }

    // Encode the first three trits with two spare-sign markers. When all
    // are nonzero and the third is negative, clear the third presence bit.
    const uint full = m[0] & m[1] & n[2];
    const uint p = n[0] | (n[2] & ~m[0]) | full;
    const uint q = n[1] | (n[2] & m[0] & ~m[1]);
    const uint x = (m[0] & ~full) | (full & ~n[0] & n[1]);
    const uint y = (m[1] & ~full) | (full & n[0]);
    const uint z = m[2] & ~full;

    // The last pair has eight nonempty states. For (0,0), use the unused
    // prefix x=0, y=0, q=1 and move these three bits to the pair instead.
    const uint empty = ~(m[3] | m[4]);
    const uint both = m[3] & m[4];
    const uint a = both | (empty & x);
    const uint b = (both & (n[3] ^ n[4])) | (m[3] & ~m[4]) | (empty & y);
    const uint c = n[3] | (~m[3] & n[4]) | (empty & q);
    const uint idx = group*8 + sg;
    ((device uint4 *) dst)[idx] = uint4(x & ~empty, y & ~empty, z, a);
    ((device uint4 *) (dst + 32*count))[idx] = uint4(b, p, q | empty, c);
    if (sg == 0) {
        device half * scales = (device half *) (dst + 64*count);
        ((device half4 *) scales)[group] = half4(d[0], d[1], d[2], d[3]);
        scales[4*count + group] = d[4];
    }
}

// Reconstruct 32 trits at a time for GEMV, or two groups of 32 for MMA.
// The sign of a zero trit is unused. Apply the presence mask before use.
template<typename T>
inline void tq1_unpack_five(
        T x, T y, T z, T a, T b, T p, T q, T c,
        thread T (&m)[5], thread T (&n)[5]) {
    const T empty = q & ~(x | y);
    x |= empty & a;
    y |= empty & b;
    q &= ~(empty & ~c);
    const T last = (p & ~x) | (q & ~y);
    const T full = last & ~z;
    m[0] = x | full;
    m[1] = y | full;
    m[2] = z | full;
    m[3] = (a | b) & ~empty;
    m[4] = (a | ~b) & ~empty;
    n[0] = p ^ (full & ~y);
    n[1] = q;
    n[2] = last;
    n[3] = c;
    n[4] = b ^ c;
}

inline void tq1_scales_five(device const half * scales, uint block, uint count, thread half (&d)[5]) {
    const half4 v = ((device const half4 *) scales)[block];
    FOR_UNROLL (short r = 0; r < 4; ++r) {
        d[r] = v[r];
    }
    d[4] = scales[4*count + block];
}

// Use the same 256-value range and symmetric int8 rounding as the CPU Q8_K dot product.
template<bool mma>
inline void tq1_write_bits(
        float value,
        threadgroup float * mx,
        device uint * bits,
        uint ib,
        ushort tid,
        ushort lane,
        ushort sg,
        uint nb,
        uint cols,
        uint col) {
    const float local = simd_max(fabs(value));
    if (lane == 0) {
        mx[sg] = local;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float d = simd_max(mx[lane%8]);
    const float scale = d != 0.0f ? 127.0f/d : 0.0f;
    const uint q = as_type<uint>((int) rint(value*scale));
    if (mma) {
        // Pair columns for the 8x8 lane layout. Preserve the same block scale
        // and signed integer activations as the bit-plane dot product.
        const uint k = ib - col*nb;
        const ushort row = 2*(sg/2) + (lane/8)%2;
        const ushort j = 8*(tid/16%4) + lane%8;
        device half * qh = (device half *) bits;
        device float * scales = (device float *) (qh + 2048*nb);
        for (uint c = col; c < 8; c += cols) {
            const ushort l = ((row & 4) << 2) | ((c & 4) << 1) | ((row & 3) << 1) | ((c >> 1) & 1);
            qh[k*2048 + l*64 + 2*j + (c & 1)] = c == col ? half(as_type<int>(q)) : 0.0h;
            if (tid == 0) {
                scales[8*k + c] = c == col && d != 0.0f ? 1.0f/scale : 0.0f;
            }
        }
    } else {
        // Q8 is symmetric. One's complement represents all values in [-127, 127].
        const uint v = simd_shuffle(q - (q >> 31), tq1_mask_lane(lane));
        FOR_UNROLL (short j = 0; j < 8; ++j) {
            const uint mask = (uint) simd_vote::vote_t(simd_ballot((v & (1u << j)) != 0));
            if (lane == j) {
                const uint k = ib - col*nb;
                bits[((k*cols + col)*8 + sg)*8 + j] = mask;
            }
        }
    }
    if (!mma && tid == 0) {
        const float factor = d != 0.0f ? 1.0f/scale : 0.0f;
        // Keep the masks contiguous. Store one FP32 scale per block at the end.
        bits[64*nb*cols + ib] = as_type<uint>(factor);
    }
}


template<bool mma>
kernel void kernel_tq1_encode_q8_impl(
        device const float * x,
        device uint * bits,
        uint2 group [[threadgroup_position_in_grid]],
        uint2 groups [[threadgroups_per_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float mx[8];
    const uint ib = group.y*groups.x + group.x;
    tq1_write_bits<mma>(x[ib*256 + tid], mx, bits, ib, tid, lane, sg, groups.x, groups.y, group.y);
}

template<bool mma>
kernel void kernel_tq1_mul_encode_q8_impl(
        device const float * x,
        device const float * factors,
        device float * out,
        device uint * bits,
        uint2 group [[threadgroup_position_in_grid]],
        uint2 groups [[threadgroups_per_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float mx[8];
    const uint ib = group.y*groups.x + group.x;
    const float v = x[256*ib + tid]*factors[256*group.x + tid];
    out[256*ib + tid] = v;
    tq1_write_bits<mma>(v, mx, bits, ib, tid, lane, sg, groups.x, groups.y, group.y);
}

template<typename T>
inline T tq1_fwht_tile(T v, threadgroup T * tile, ushort tid, ushort lane, ushort sg) {
    // First five butterfly steps within a SIMD group, then transpose in threadgroup
    // memory so that the remaining five steps can use the same shuffle pattern.
    FOR_UNROLL (ushort i = 1; i < 32; i *= 2) {
        const T w = simd_shuffle_xor(v, i);
        v = (lane & i) ? w - v : w + v;
    }
    tile[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ushort p = lane*32 + sg;
    v = tile[p];
    FOR_UNROLL (ushort i = 1; i < 32; i *= 2) {
        const T w = simd_shuffle_xor(v, i);
        v = (lane & i) ? w - v : w + v;
    }
    tile[p] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tile[tid];
}

// After preflight the only consumer is a TQ1 projection in this encoder.
template<bool recurrent, bool mma = false, bool save = false, bool attention = false, bool prefill = false>
kernel void kernel_tq1_transform(
        device const float * x,
        device const float * gain,
        device const float * y,
        device const float * signs,
        device uint * bits,
        constant float & eps,
        device const float * key,
        device const float * val,
        device const float * g,
        device const float * beta,
        device float * pk,
        device float * pv,
        device float * pg,
        device float * pb,
        constant uint & saved,
        uint2 gid [[threadgroup_position_in_grid]],
        uint2 grid [[threadgroups_per_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint group = gid.x;
    const uint col   = gid.y;
    x += (recurrent || attention ? 6144 : 17408)*col;
    y += (attention ? 12288 : recurrent ? 6144 : 17408)*col;
    threadgroup float4 values[256];
    threadgroup float * tile = (threadgroup float *) values;
    threadgroup float mx[32];
    const uint idx = group*1024 + tid;
    // In a long prefill the four source views point at the retained
    // suffix. Only the retained columns belong in the replay cache.
    if (save && col < saved) {
        if (idx < 2048) {
            pk[col*2048 + idx] = key[col*2048 + idx];
        }
        pv[col*6144 + idx] = val[col*10240 + idx];
        if (idx < 48) {
            pg[col*48 + idx] = g[col*48 + idx];
            pb[col*48 + idx] = beta[col*48 + idx];
        }
    }
    float v;
    if (recurrent) {
        if (tid < 256) {
            const ushort head = group*8 + sg;
            const ushort pos = (head/3 + (head%3)*16)*32 + lane;
            const float4 a = ((device const float4 *) x)[pos];
            const float4 z = ((device const float4 *) y)[pos];
            const float scale = 1.0f/sqrt(simd_sum(dot(a, a))/128.0f + eps);
            // Same-lane shuffles keep Metal from reassociating these products.
            // Round at the same points as the separate normalization and SiLU kernels.
            const float4 scaled = simd_shuffle(a*scale, lane);
            const float4 norm = simd_shuffle(scaled*((device const float4 *) gain)[lane], lane);
            const float4 gate = simd_shuffle(z/(1.0f + exp(-z)), lane);
            values[tid] = (norm*gate)*(1.0f/32.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = tile[tid];
    } else if (attention) {
        const float z = y[(idx/256)*512 + idx%256];
        const float gate = simd_shuffle(1.0f/(1.0f + exp(-z)), lane);
        v = (x[idx]*gate)*(1.0f/32.0f);
    } else {
        const float a = x[idx];
        const float silu = a/(1.0f + exp(-a));
        v = (silu*y[idx])*(1.0f/32.0f);
    }
    v = tq1_fwht_tile(v, tile, tid, lane, sg)*signs[idx];
    const uint nb = grid.x*4;
    if (prefill) {
        // The prefill projection packs neighboring tokens together, so
        // materialize the signed FP32 transform in private scratch.
        ((device float *) bits)[col*nb*256 + idx] = v;
    } else {
        tq1_write_bits<mma>(v, mx + (sg/8)*8, bits, idx/256 + col*nb, tid%256, lane, sg%8, nb, grid.y, col);
    }
}

typedef decltype(kernel_tq1_transform<true>) kernel_tq1_transform_t;
template [[host_name("kernel_tq1_bit_fwht_gdn")]]    kernel kernel_tq1_transform_t kernel_tq1_transform<true, false, false, false, true>;
template [[host_name("kernel_tq1_bit_fwht_save")]]   kernel kernel_tq1_transform_t kernel_tq1_transform<true, false, true, false, true>;
template [[host_name("kernel_tq1_gdn_fwht")]]    kernel kernel_tq1_transform_t kernel_tq1_transform<true>;
template [[host_name("kernel_tq1_swiglu_fwht")]] kernel kernel_tq1_transform_t kernel_tq1_transform<false>;
template [[host_name("kernel_tq1_swiglu_fwht_mma")]] kernel kernel_tq1_transform_t kernel_tq1_transform<false, true>;
template [[host_name("kernel_tq1_save_fwht")]]     kernel kernel_tq1_transform_t kernel_tq1_transform<true, false, true>;
template [[host_name("kernel_tq1_save_fwht_mma")]] kernel kernel_tq1_transform_t kernel_tq1_transform<true, true, true>;
template [[host_name("kernel_tq1_attn_fwht")]]     kernel kernel_tq1_transform_t kernel_tq1_transform<false, false, false, true>;
template [[host_name("kernel_tq1_attn_fwht_mma")]] kernel kernel_tq1_transform_t kernel_tq1_transform<false, true, false, true>;

// Qwen 5120-wide decode: compute the common RMS in each 1024-value Hadamard tile.
template<bool mma>
kernel void kernel_tq1_rms_fwht_q8_impl(
        device const float4 * x,
        device const float4 * gain,
        device const float * signs,
        device float * normalized,
        device float * raw,
        device float * dst,
        device uint * bits,
        constant float & eps,
        uint2 gid [[threadgroup_position_in_grid]],
        uint2 grid [[threadgroups_per_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint group = gid.x;
    const uint col   = gid.y;
    x += 1280*col;
    normalized += 5120*col;
    raw += 5120*col;
    dst += 5120*col;
    threadgroup float tile[1024];
    threadgroup float partial[32];
    threadgroup float mx[32];

    // Match rms_norm_mul_f32_4's float4 multiply and reduction order.
    const uint idx = group*1024 + tid;
    float sum = 0.0f;
    for (uint i = tid; i < 1280; i += 1024) {
        sum += dot(x[i], x[i]);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = 1.0f/sqrt(simd_sum(partial[lane])/5120.0f + eps);
    const float4 z = (x[idx/4]*scale)*gain[idx/4];
    normalized[idx] = z[idx%4];
    float v = z[idx%4]*(1.0f/32.0f);

    v = tq1_fwht_tile(v, tile, tid, lane, sg);
    if (raw != dst) {
        raw[idx] = v;
    }
    v *= signs[idx];
    dst[idx] = v;
    tq1_write_bits<mma>(v, mx + (sg/8)*8, bits, idx/256 + col*grid.x*4, tid%256, lane, sg%8, 20, grid.y, col);
}

typedef decltype(kernel_tq1_rms_fwht_q8_impl<false>) kernel_tq1_rms_fwht_q8_t;
template [[host_name("kernel_tq1_rms_fwht_q8")]]     kernel kernel_tq1_rms_fwht_q8_t kernel_tq1_rms_fwht_q8_impl<false>;
template [[host_name("kernel_tq1_rms_fwht_q8_mma")]] kernel kernel_tq1_rms_fwht_q8_t kernel_tq1_rms_fwht_q8_impl<true>;

// Each lane computes two adjacent columns of five output tiles.
inline void tq1_matrix_codes(
        device const uint * masks,
        uint block, ushort fn, uint count,
        thread uint4 (&codes)[5]) {
    const uint idx = block*8 + fn;
    device const uint4 * lo = (device const uint4 *) masks;
    device const uint4 * hi = lo + 8*count;
    const uint4 l0 = lo[idx];
    const uint4 l1 = lo[idx + 1];
    const uint4 h0 = hi[idx];
    const uint4 h1 = hi[idx + 1];
    uint2 m[5], n[5];
    tq1_unpack_five(uint2(l0.x, l1.x), uint2(l0.y, l1.y), uint2(l0.z, l1.z), uint2(l0.w, l1.w),
                    uint2(h0.x, h1.x), uint2(h0.y, h1.y), uint2(h0.z, h1.z), uint2(h0.w, h1.w), m, n);
    FOR_UNROLL (short r = 0; r < 5; ++r) {
        const uint2 neg = n[r] & m[r];
        const uint2 a = (m[r] & 0x55555555u) | ((neg << 1) & 0xaaaaaaaau);
        const uint2 b = ((m[r] >> 1) & 0x55555555u) | (neg & 0xaaaaaaaau);
        codes[r] = uint4(a.x, b.x, a.y, b.y);
    }
}

// Lay out the FP16 activation fragments for a SIMD-group matrix multiply.
// Position is the fastest varying dimension. Pad unused positions with zero.
kernel void kernel_tq1_batch_pack(
        device const float * src,
        device half * dst,
        constant uint4 & shape,
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint nb = shape.x;
    const uint tiles = shape.w;
    const ushort row = 2*(sg/2) + (lane/8)%2;
    const ushort j = 8*(tid/16%4) + lane%8;
    const ushort col = group.y%8;
    const ushort l = ((row & 4) << 2) | ((col & 4) << 1) | ((row & 3) << 1) | ((col >> 1) & 1);
    const uint tile = group.y/8;
    const uint part = (tile/tiles*nb + group.x)*1024 + 32*j + l;
    const uint pos = (part*tiles + tile%tiles)*2 + (col & 1);
    dst[pos] = group.y < shape.z ? half(src[(group.y*nb + group.x)*256 + tid]) : 0.0h;
}

// One group packs 32 complete positions of a 256-element activation block.
// Assemble four adjacent half2 fragments in registers before a single
// 16-byte write. The byte layout matches kernel_tq1_batch_pack exactly.
kernel void kernel_tq1_prefill_pack32(
        device const float * src,
        device uint4 * dst,
        constant uint4 & shape,
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint stride = shape.x*256;
    const ushort pair = tid/256;
    const ushort row = 2*(tid/64%4) + (lane/8)%2;
    const ushort j = 8*(tid/16%4) + lane%8;
    const ushort l = ((row & 4) << 2) | ((pair & 2) << 2) | ((row & 3) << 1) | (pair & 1);
    src += (group.y*32 + 2*pair)*stride + group.x*256 + tid%256;
    uint4 packed;
    FOR_UNROLL (short tile = 0; tile < 4; ++tile) {
        packed[tile] = as_type<uint>(half2(src[(8*tile)*stride], src[(8*tile + 1)*stride]));
    }
    dst[(group.y*shape.x + group.x)*1024 + j*32 + l] = packed;
}

template<short tiles>
kernel void kernel_tq1_batch(
        device const uint * masks,
        device const half2 * y,
        device float * out,
        constant uint4 & shape,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short nr = 5;
    constexpr short nsg = 4;
    const uint nb = shape.x;
    const uint rows = shape.y;
    const uint groups = (rows + 4)/5;
    const uint count = nb*groups;
    const uint first = group.x*nr*8;
    const ushort fm = ((lane/4) & 4) + ((lane/2)%4);
    const ushort fn = ((lane/4) & 2)*2 + (lane%2)*2;
    device const half * deltas = (device const half *) (masks + 64*count);
    threadgroup float2 partial[nsg*tiles*nr*32];
    float2 total[nr][tiles] = {};

    for (uint ib = sg; ib < nb; ib += nsg) {
        uint4 codes[nr];
        half delta[nr];
        const uint block = ib*groups + min(group.x*8 + fm, groups - 1);
        tq1_matrix_codes(masks, block, fn, count, codes);
        tq1_scales_five(deltas, block, count, delta);
        simdgroup_float8x8 sums[nr][tiles];
        FOR_UNROLL (short r = 0; r < nr; ++r) {
            FOR_UNROLL (short c = 0; c < tiles; ++c) {
                sums[r][c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }
        FOR_UNROLL (short j = 0; j < 32; ++j) {
            simdgroup_half8x8 a[nr];
            FOR_UNROLL (short r = 0; r < nr; ++r) {
                // Move two codes directly into bits 15:14 of a half2. This produces
                // exactly 0 and +/-2. The original scale above compensates by 1/2.
                const uint z = (codes[r][j/8] << (14 - 2*(j%8))) & 0xc000c000u;
                const half2 pair = as_type<half2>(z);
                a[r].thread_elements()[0] = pair.x;
                a[r].thread_elements()[1] = pair.y;
            }
            FOR_UNROLL (short c = 0; c < tiles; ++c) {
                const half2 pair = y[((group.y*nb + ib)*1024 + j*32 + lane)*tiles + c];
                simdgroup_half8x8 b;
                b.thread_elements()[0] = pair.x;
                b.thread_elements()[1] = pair.y;
                FOR_UNROLL (short r = 0; r < nr; ++r) {
                    simdgroup_multiply_accumulate(sums[r][c], a[r], b, sums[r][c]);
                }
            }
        }
        FOR_UNROLL (short r = 0; r < nr; ++r) {
            FOR_UNROLL (short c = 0; c < tiles; ++c) {
                total[r][c] += float2(sums[r][c].thread_elements()[0], sums[r][c].thread_elements()[1])*(0.5f*float(delta[r]));
            }
        }
    }
    FOR_UNROLL (short r = 0; r < nr; ++r) {
        FOR_UNROLL (short c = 0; c < tiles; ++c) {
            partial[((r*tiles + c)*nsg + sg)*32 + lane] = total[r][c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short i = sg; i < nr*tiles; i += nsg) {
        float2 sum = 0.0f;
        FOR_UNROLL (short j = 0; j < nsg; ++j) {
            sum += partial[(i*nsg + j)*32 + lane];
        }
        const uint row = first + nr*fm + i/tiles;
        if (row >= rows) {
            continue;
        }
        const uint col = (group.y*tiles + i%tiles)*8 + fn;
        if (col < shape.z) {
            out[col*rows + row] = sum.x;
        }
        if (col + 1 < shape.z) {
            out[(col + 1)*rows + row] = sum.y;
        }
    }
}
typedef decltype(kernel_tq1_batch<2>) kernel_tq1_batch_t;
template [[host_name("kernel_tq1_batch_16")]] kernel kernel_tq1_batch_t kernel_tq1_batch<2>;
template [[host_name("kernel_tq1_batch_24")]] kernel kernel_tq1_batch_t kernel_tq1_batch<3>;
template [[host_name("kernel_tq1_batch_32")]] kernel kernel_tq1_batch_t kernel_tq1_batch<4>;

typedef decltype(kernel_tq1_encode_q8_impl<true>) kernel_tq1_encode_q8_t;
template [[host_name("kernel_tq1_encode_q8")]] kernel kernel_tq1_encode_q8_t kernel_tq1_encode_q8_impl<false>;
template [[host_name("kernel_tq1_encode_q8_mma")]] kernel kernel_tq1_encode_q8_t kernel_tq1_encode_q8_impl<true>;

typedef decltype(kernel_tq1_mul_encode_q8_impl<true>) kernel_tq1_mul_encode_q8_t;
template [[host_name("kernel_tq1_mul_encode_q8")]] kernel kernel_tq1_mul_encode_q8_t kernel_tq1_mul_encode_q8_impl<false>;
template [[host_name("kernel_tq1_mul_encode_q8_mma")]] kernel kernel_tq1_mul_encode_q8_t kernel_tq1_mul_encode_q8_impl<true>;

// One SIMD group handles five 8x8 tiles of (output rows, token positions).
// Input coordinates follow the same Apple SIMD matrix layout as mul_mv_mma.
// A word represents two groups of eight trits. Shift the pair into bits 15:14
// of half2 to reinterpret 00, 01 and 11 as +0, +2 and -2. There is no per-weight
// integer-to-float conversion. The block scale cancels the factor of two.
// The other operand consists of int8 values stored exactly as half. Each 256-value
// integer dot product fits in the exact range of the float accumulator.
kernel void kernel_tq1_q8_mma(
        device const uint * data,
        device const half2 * y,
        device float * dst,
        constant uint4 & shape,
        device const float * residual,
        uint group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short nsg = 8;
    constexpr short tiles = 5;
    const uint nb = shape.x;
    const uint rows = shape.y;
    const uint groups = (rows + 4)/5;
    const ushort fm = ((lane/4) & 4) + ((lane/2)%4);
    const ushort fn = ((lane/4) & 2)*2 + (lane%2)*2;
    const uint first = group*8*tiles;
    device const half * deltas = (device const half *) (data + 64*nb*groups);
    device const float2 * scales = (device const float2 *) (y + nb*1024);
    threadgroup float2 partials[nsg*tiles*32];
    float2 tot[tiles] = {};

    for (uint ib = sg; ib < nb; ib += nsg) {
        uint4 packed[tiles];
        half d[tiles];
        const uint block = ib*groups + min(group*8 + fm, groups - 1);
        tq1_matrix_codes(data, block, fn, nb*groups, packed);
        tq1_scales_five(deltas, block, nb*groups, d);
        const float2 dy = scales[ib*4 + fn/2];
        simdgroup_float8x8 sums[tiles];
        FOR_UNROLL (short r = 0; r < tiles; ++r) {
            sums[r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        FOR_UNROLL (short j = 0; j < 32; ++j) {
            const half2 v = y[ib*1024 + lane*32 + j];
            simdgroup_half8x8 b;
            b.thread_elements()[0] = v.x;
            b.thread_elements()[1] = v.y;
            FOR_UNROLL (short r = 0; r < tiles; ++r) {
                const uint code = (packed[r][j/8] << (14 - 2*(j%8))) & 0xc000c000u;
                const half2 pair = as_type<half2>(code);
                simdgroup_half8x8 a;
                a.thread_elements()[0] = pair.x;
                a.thread_elements()[1] = pair.y;
                simdgroup_multiply_accumulate(sums[r], a, b, sums[r]);
            }
        }
        FOR_UNROLL (short r = 0; r < tiles; ++r) {
            const float2 dot = float2(sums[r].thread_elements()[0], sums[r].thread_elements()[1]);
            tot[r] += dot*(dy*(0.5f*float(d[r])));
        }
    }

    FOR_UNROLL (short r = 0; r < tiles; ++r) {
        partials[(r*nsg + sg)*32 + lane] = tot[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < tiles) {
        float2 sum = 0.0f;
        FOR_UNROLL (short j = 0; j < nsg; ++j) {
            sum += partials[(sg*nsg + j)*32 + lane];
        }
        const uint row = first + tiles*fm + sg;
        FOR_UNROLL (ushort e = 0; e < 2; ++e) {
            if (row < rows && uint(fn + e) < shape.z) {
                const uint pos = (fn + e)*rows + row;
                dst[pos] = shape.w ? sum[e] + residual[pos] : sum[e];
            }
        }
    }
}

template<short nc, bool add = false, bool batch = false, bool whole = false>
kernel void kernel_mul_mv_tq1_popcount(
        device const uint * masks,
        device const uint * bits,
        device float * out,
        constant uint4 & shape,
        device const float * residual,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short nr = 5;
    const uint nb = shape.x;
    const uint groups = (shape.y + nr - 1)/nr;
    // Both passes read the complete input and write disjoint columns.
    const uint cols = batch ? shape.z : nc;
    const uint first = batch ? shape.w + group.y*nc : 0;
    const uint warp = group.x*(nc == 1 ? 8 : 2) + sg;
    const uint g = whole ? 4*warp + lane/8 : warp;
    if (g >= groups) {
        return;
    }
    const uint row = g*nr;
    const uint l = lane%8;
    const uint count = groups*nb;
    device const uint4 * lo = (device const uint4 *) masks;
    device const uint4 * hi = lo + 8*count;
    device const half * scales = (device const half *) (masks + 64*count);
    float sums[nc][nr] = {};

    for (uint ib = whole ? 0 : lane/8; ib < nb; ib += whole ? 1 : 4) {
        const uint block = ib*groups + g;
        const uint idx = block*8 + l;
        const uint4 a = lo[idx];
        const uint4 b = hi[idx];
        uint m[nr], n[nr];
        half d[nr];
        tq1_unpack_five(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, m, n);
        tq1_scales_five(scales, block, count, d);
        FOR_UNROLL (short col = 0; col < nc; ++col) {
            const float scale = as_type<float>(bits[64*cols*nb + (first + col)*nb + ib]);
            uint planes[8];
            FOR_UNROLL (short j = 0; j < 8; ++j) {
                planes[j] = bits[((ib*cols + first + col)*8 + l)*8 + j];
            }
            FOR_UNROLL (short r = 0; r < nr; ++r) {
                // The bit weights sum to zero, so XOR negates x without a correction.
                int dot = 0;
                FOR_UNROLL (short j = 0; j < 8; ++j) {
                    dot += (int) popcount((planes[j] ^ n[r]) & m[r])*(j == 7 ? -127 : (1 << j));
                }
                if (whole) {
                    // Match the lookup reduction for a short prompt. One
                    // group of eight lanes covers the entire scale block.
                    dot = quad_sum(dot);
                    dot += simd_shuffle_xor(dot, 4);
                    sums[col][r] = fma(float(dot)*scale, float(d[r]), sums[col][r]);
                } else {
                    sums[col][r] += float(dot)*(float(d[r])*scale);
                }
            }
        }
    }
    FOR_UNROLL (short col = 0; col < nc; ++col) {
        FOR_UNROLL (short r = 0; r < nr; ++r) {
            const float value = whole ? sums[col][r] : simd_sum(sums[col][r]);
            if ((whole ? l : lane) == 0 && row + r < shape.y) {
                const uint pos = (first + col)*shape.y + row + r;
                out[pos] = add ? value + residual[pos] : value;
            }
        }
    }
}

typedef decltype(kernel_mul_mv_tq1_popcount<1>) kernel_tq1_bits_t;

template [[host_name("kernel_tq1_block_2")]]     kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<2, false, false, true>;
template [[host_name("kernel_tq1_block_3")]]     kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<3, false, false, true>;
template [[host_name("kernel_tq1_block_add_2")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<2, true,  false, true>;
template [[host_name("kernel_tq1_block_add_3")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<3, true,  false, true>;

template [[host_name("kernel_mul_mv_tq1_popcount_1")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<1>;
template [[host_name("kernel_mul_mv_tq1_popcount_2")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<2>;
template [[host_name("kernel_mul_mv_tq1_popcount_3")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<3>;
template [[host_name("kernel_mul_mv_tq1_popcount_4")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<4>;
template [[host_name("kernel_mul_mv_tq1_popcount_5")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<5>;
template [[host_name("kernel_mul_mv_tq1_popcount_6")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<6>;
template [[host_name("kernel_mul_mv_tq1_popcount_7")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<7>;
template [[host_name("kernel_mul_mv_tq1_popcount_8")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<8>;

template [[host_name("kernel_tq1_bit_batch_1")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<1, false, true>;
template [[host_name("kernel_tq1_bit_batch_2")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<2, false, true>;
template [[host_name("kernel_tq1_bit_batch_3")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<3, false, true>;
template [[host_name("kernel_tq1_bit_batch_4")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<4, false, true>;

template [[host_name("kernel_mul_mv_tq1_popcount_add_1")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<1, true>;
template [[host_name("kernel_mul_mv_tq1_popcount_add_2")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<2, true>;
template [[host_name("kernel_mul_mv_tq1_popcount_add_3")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<3, true>;
template [[host_name("kernel_mul_mv_tq1_popcount_add_4")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<4, true>;
template [[host_name("kernel_mul_mv_tq1_popcount_add_5")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<5, true>;
template [[host_name("kernel_mul_mv_tq1_popcount_add_6")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<6, true>;
template [[host_name("kernel_mul_mv_tq1_popcount_add_7")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<7, true>;
template [[host_name("kernel_mul_mv_tq1_popcount_add_8")]] kernel kernel_tq1_bits_t kernel_mul_mv_tq1_popcount<8, true>;

template<int nr0, typename args_t>
void kernel_mul_mv_tq1_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00/QK_K;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int first_row = (tgpig.x*NSG + sgitg)*nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;
    const uint64_t offset1 = r1*args.nb11 + i12*args.nb12 + i13*args.nb13;
    device const float * y = (device const float *) (src1 + offset1);
    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;
    if (first_row >= args.ne01) {
        return;
    }

    device const block_tq1_0 * x[nr0];
    const uint64_t batch_offset = (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        const int r = min(first_row + row, args.ne01 - 1);
        x[row] = (device const block_tq1_0 *) (src0 + batch_offset + r*args.nb01);
    }

    // The FP32 path needs no extra weight buffer. Each lane handles three full bytes and one tail trit.
    constexpr float pow3[5] = { 3.0f, 9.0f, 27.0f, 81.0f, 243.0f };
    const short l = tiisg % 16;
    const uint tail_mul = l < 4 ? 1 : l < 8 ? 3 : l < 12 ? 9 : 27;
    float sum[nr0] = {0.0f};

    for (int ib = tiisg/16; ib < nb; ib += N_SIMDWIDTH/16) {
        device const float * yp = y + ib*QK_K + l;
        float v[16];
        FOR_UNROLL (short j = 0; j < 16; ++j) {
            v[j] = yp[16*j];
        }

        // For successive quotients f[j] = floor(q*3^j/256), trit j is f[j+1] - 3*f[j] - 1.
        // Fold the second term and the constant into the activations shared across the rows.
        float bias = 0.0f;
        FOR_UNROLL (short j = 0; j < 15; ++j) {
            bias -= v[j];
        }
        FOR_UNROLL (short j = 0; j < 8; ++j) {
            v[j] -= 3.0f*v[j + 2];
        }
        FOR_UNROLL (short j = 10; j < 14; ++j) {
            v[j] -= 3.0f*v[j + 1];
        }

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_tq1_0 & xb = x[row][ib];
            const float b0 = xb.qs[l];
            const float b1 = xb.qs[16 + l];
            const float b2 = xb.qs[32 + l];
            float s = bias;
            FOR_UNROLL (short j = 0; j < 5; ++j) {
                const float a = pow3[j]*(1.0f/256.0f);
                s += v[2*j]*floor(b0*a);
                s += v[2*j + 1]*floor(b1*a);
                s += v[10 + j]*floor(b2*a);
            }
            s += v[15]*tq1_0_trit(xb.qh[l%4], tail_mul);
            sum[row] += float(xb.d)*s;
        }
    }

    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        const float total = simd_sum(sum[row]);
        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = total;
        }
    }
}

[[host_name("kernel_mul_mv_tq1_0_f32")]]
kernel void kernel_mul_mv_tq1_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_tq1_0_f32_impl<N_R0_TQ1_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_tq2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_tq2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_tq2_0 *) ((device char *) src0 + offset0);
    }

    float sumf[nr0] = {0.f};

    // 8 threads per block, NBLOCK blocks per pass, 2 halves per block per pass
    constexpr short NBLOCK = 4;

    constexpr short NB = N_SIMDWIDTH/NBLOCK; // threads per block

    const short blk = tiisg / NB;    // 0..NBLOCK-1, block handled by this thread
    const short htg = tiisg % NB;    // 0..NB-1, thread within block (0..7)

    // byte and y base offsets within the block (32 elements per thread, 4 per byte)
    device const float4 * yb4 = (device const float4 *)(y + 4*htg + blk*QK_K);

    // hoisted per-byte coefficients (from y) and total y-sum, shared across rows
    // ref: https://github.com/ggml-org/llama.cpp/pull/26980
    float4 coef[4];

    for (int ib = blk; ib < nb; ib += NBLOCK) {
        FOR_UNROLL (short h0 = 0; h0 < 2; ++h0) {
            const float4 y0 = yb4[ 0 + 32*h0];
            const float4 y1 = yb4[ 8 + 32*h0];
            const float4 y2 = yb4[16 + 32*h0];
            const float4 y3 = yb4[24 + 32*h0];

            float sumy = 0.f;
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                coef[j] = float4(
                        y0[j],
                        y1[j] - 4.0f*y0[j],
                        y2[j] - 4.0f*y1[j],
                        y3[j] - 4.0f*y2[j]);

                sumy += (y0[j] + y1[j]) + (y2[j] + y3[j]);
            }

            FOR_UNROLL (short row = 0; row < nr0; ++row) {
                device const block_tq2_0 & xb = ax[row][ib];
                device const uchar * qs = xb.qs + 4*htg + 32*h0;

                float sum = -sumy;
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    // express the 2-bit field shifts (v>>2, v>>4, v>>6) as float floor ops
                    const float v = (float)qs[j];

                    const float f0 = v;
                    const float f1 = floor(v*0.25f);    // v>>2
                    const float f2 = floor(v*0.0625);   // v>>4
                    const float f3 = floor(v*0.015625); // v>>6

                    sum += coef[j][0]*f0 + coef[j][1]*f1 + coef[j][2]*f2 + coef[j][3]*f3;
                }

                sumf[row] += xb.d * sum;
            }
        }

        yb4 += QK_K * NBLOCK / 4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_tq2_0_f32")]]
kernel void kernel_mul_mv_tq2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_tq2_0_f32_impl<N_R0_TQ2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

//
// matrix-vector multiplication
//

typedef void (kernel_mul_mv_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg);

typedef void (kernel_mul_mv2_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg);

template<kernel_mul_mv_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, tgpig, tiisg);
}

template<kernel_mul_mv2_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(mmv_fn<kernel_mul_mv_t_t_disp<half, half, ggml_metal_kargs_mul_mv>>) mul_mv_disp_fn_t;

template<mul_mv_disp_fn_t disp_fn>
kernel void kernel_mul_mv_id(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int iid1 = tgpig.z/args.nei0;
    const int idx  = tgpig.z%args.nei0;

    tgpig.z = 0;

    const int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];

    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;

    const int64_t i1 = idx;
    const int64_t i2 = i12;

    device char * dst_cur = dst + (i1*args.ne0 + i2*args.ne1*args.ne0)*sizeof(float);

    if (i02 == -1) {
        device float * dst_f32 = (device float *) dst_cur;
        const ushort nth = ntg.x*ntg.y*ntg.z;
        for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
            dst_f32[i0] = 0.0f;
        }
        return;
    }

    device const char * src0_cur = src0s + i02*args.nb02;
    device const char * src1_cur = src1  + i11*args.nb11 + i12*args.nb12;

    ggml_metal_kargs_mul_mv args0 = {
        /*.ne00 =*/ args.ne00,
        /*.ne01 =*/ args.ne01,
        /*.ne02 =*/ 1, // args.ne02,
        /*.nb00 =*/ args.nb00,
        /*.nb01 =*/ args.nb01,
        /*.nb02 =*/ args.nb02,
        /*.nb03 =*/ args.nb02, // args.ne02 == 1
        /*.ne10 =*/ args.ne10,
        /*.ne11 =*/ 1, // args.ne11,
        /*.ne12 =*/ 1, // args.ne12,
        /*.nb10 =*/ args.nb10,
        /*.nb11 =*/ args.nb11,
        /*.nb12 =*/ args.nb12,
        /*.nb13 =*/ args.nb12, // ne12 == 1
        /*.ne0  =*/ args.ne0,
        /*.ne1  =*/ 1, // args.ne1,
        /*.nr0  =*/ args.nr0,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    disp_fn(
        args0,
        /* src0 */ src0_cur,
        /* src1 */ src1_cur,
        /* dst  */ dst_cur,
        shmem,
        tgpig,
        tiitg,
        tiisg,
        sgitg);
}

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>) kernel_mul_mv_id_t;

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float>>>) kernel_mul_mv_id_4_t;

// Pack 16 signed Q8 values into eight bit planes. One activation block is
// shared by all output rows. The final scale stays in float.
struct puli_activation {
    ushort planes[8];
    float scale;
};

kernel void kernel_puli_pack(
        device const float * x,
        device puli_activation * out,
        constant uint & count,
        uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    float peak = 0;
    FOR_UNROLL (int j = 0; j < 16; ++j) {
        peak = max(peak, abs(x[16*i+j]));
    }
    const float inv = peak > 0 ? 127.0f/peak : 0.0f;
    ushort4 lo = 0, hi = 0;
    FOR_UNROLL (int j = 0; j < 16; ++j) {
        const ushort q = ushort(int(rint(x[16*i+j]*inv)));
        const ushort4 bits = ushort4(q) >> ushort4(0, 1, 2, 3);
        lo |= (bits & 1u) << j;
        hi |= ((bits >> 4) & 1u) << j;
    }
    FOR_UNROLL (int j = 0; j < 4; ++j) {
        out[i].planes[j] = lo[j];
        out[i].planes[j+4] = hi[j];
    }
    out[i].scale = peak/127.0f;
}

// XOR complements each negative contribution. In two's complement ~x = -x-1,
// so add one for every negative trit. The sign plane has weight -128.
inline int puli_dot(uint mask, device const puli_activation & a) {
    const ushort nz = ushort(mask), neg = ushort(mask >> 16) & nz;
    int sum = popcount(neg);
    FOR_UNROLL (int k = 0; k < 8; ++k) {
        const int bits = popcount(ushort((a.planes[k] ^ neg) & nz));
        sum += bits * (k == 7 ? -128 : (1 << k));
    }
    return sum;
}

template <uint N>
kernel void kernel_puli_bits(
        device const block_puli * w,
        device const puli_activation * x,
        device float * dst,
        constant uint4 & shape,
        uint2 pos [[threadgroup_position_in_grid]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint R = N == 1 ? 4 : 1;
    const uint row = R*(4*pos.x + sg);
    if (row >= shape.y) return;
    float acc[R][N] = {};
    for (uint i = lane; i < shape.x; i += 32) {
        FOR_UNROLL (uint r = 0; r < R; ++r) {
            device const block_puli & b = w[min(row+r,shape.y-1)*(shape.x/16)+i/16];
            const uint g = i%16;
            const uint mask = b.masks[g];
            const float d = puli_scale(b, g);
            FOR_UNROLL (uint j = 0; j < N; ++j) {
                const uint token = min(N*pos.y+j, shape.z-1);
                device const puli_activation & a = x[token*shape.x+i];
                acc[r][j] += d * a.scale * float(puli_dot(mask, a));
            }
        }
    }
    FOR_UNROLL (uint r = 0; r < R; ++r) {
        FOR_UNROLL (uint j = 0; j < N; ++j) {
            const float sum = simd_sum(acc[r][j]);
            if (!lane && row+r < shape.y && N*pos.y+j < shape.z) dst[(N*pos.y+j)*shape.y + row+r] = sum;
        }
    }
}

template [[host_name("kernel_puli_popcount")]]   kernel decltype(kernel_puli_bits<1>) kernel_puli_bits<1>;
template [[host_name("kernel_puli_popcount_4")]] kernel decltype(kernel_puli_bits<4>) kernel_puli_bits<4>;

// Evaluate a signed integer coefficient by shift-and-add. Q5_0 has an
// inverted sign bit (offset binary), Q8_0 is already two's complement.
template<int B>
inline float puli_integer(uint q, float x) {
    float sum = (q & (1u << (B-1))) ? -x : 0.0f;
    FOR_UNROLL (int j = B-2; j >= 0; --j) {
        sum = sum + sum + ((q & (1u << j)) ? x : 0.0f);
    }
    return sum;
}

inline float puli_group(device const block_q5_0 & b, device const char * x, ulong stride) {
    float sum = 0;
    FOR_UNROLL (uint k = 0; k < 16; ++k) {
        const uint bits = b.qs[k];
        const uint lo = ((~uint(b.qh[k/8]) >> (k%8)) & 1u) << 4;
        const uint hi = ((~uint(b.qh[k/8+2]) >> (k%8)) & 1u) << 4;
        sum += puli_integer<5>((bits & 15) | lo, *(device const float *)(x + k*stride));
        sum += puli_integer<5>((bits >> 4) | hi, *(device const float *)(x + (k+16)*stride));
    }
    return sum * float(b.d);
}

inline float puli_group(device const block_q8_0 & b, device const char * x, ulong stride) {
    float sum = 0;
    FOR_UNROLL (uint k = 0; k < 32; ++k) {
        sum += puli_integer<8>(uint(b.qs[k]), *(device const float *)(x + k*stride));
    }
    return sum * float(b.d);
}

template<typename T>
kernel void kernel_puli_linear(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * weights,
        device const char * input,
        device float * dst,
        uint2 pos [[threadgroup_position_in_grid]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint row = 4*pos.x+sg;
    if (row >= uint(args.ne01)) return;
    device const T * w = (device const T *)(weights + row*args.nb01);
    const uint batch = pos.y/args.ne11;
    device const char * x = input + (pos.y%args.ne11)*args.nb11 +
        (batch%args.ne12)*args.nb12 + (batch/args.ne12)*args.nb13;
    float acc = 0;
    for (uint k = lane; k < uint(args.ne00)/32; k += 32) {
        acc += puli_group(w[k], x + 32*k*args.nb10, args.nb10);
    }
    acc = simd_sum(acc);
    if (!lane) dst[pos.y*args.ne01+row] = acc;
}

template [[host_name("kernel_puli_linear_q5")]] kernel decltype(kernel_puli_linear<block_q5_0>) kernel_puli_linear<block_q5_0>;
template [[host_name("kernel_puli_linear_q8")]] kernel decltype(kernel_puli_linear<block_q8_0>) kernel_puli_linear<block_q8_0>;

// Non-ternary Pack-of-Pups projections are BF16 values stored in F16/F32.
// Evaluate the significand by doubling and adding, then apply the exponent.
inline float bit_linear_term(float w, float x) {
    const uint bits = as_type<uint>(w);
    const int exponent = int((bits >> 23) & 255);
    const float signed_x = as_type<float>(as_type<uint>(x) ^ (bits & 0x80000000u));
    float sum = exponent ? signed_x : 0.0f;
    #pragma unroll
    for (int i = 22; i >= 16; --i) {
        sum = sum + sum + ((bits & (1u << i)) ? signed_x : 0.0f);
    }
    // Keep any remaining fraction bits on higher-precision inputs.
    int shift = max(exponent, 1) - 127 - 7;
    if (bits & 65535u) {
        for (int i = 15; i >= 0; --i) {
            sum = sum + sum + ((bits & (1u << i)) ? signed_x : 0.0f);
        }
        shift -= 16;
    }
    return ldexp(sum, shift);
}

template<typename T, uint N>
kernel void kernel_bit_linear(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * weights,
        device const char * input,
        device float * dst,
        uint2 pos [[threadgroup_position_in_grid]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint row = 4*pos.x + sg;
    if (row >= uint(args.ne01)) {
        return;
    }
    device const T * w = (device const T *)(weights + row*args.nb01);
    const uint count = args.ne1;
    device const char * x[N];
    float acc[N] = {};
    #pragma unroll
    for (uint j = 0; j < N; ++j) {
        const uint token = min(N*pos.y + j, count-1);
        const uint batch = token/args.ne11;
        x[j] = input + (token%args.ne11)*args.nb11 +
            (batch%args.ne12)*args.nb12 + (batch/args.ne12)*args.nb13;
    }
    for (uint k = lane; k < uint(args.ne00); k += 32) {
        const float weight = float(w[k]);
        #pragma unroll
        for (uint j = 0; j < N; ++j) {
            acc[j] += bit_linear_term(weight, *(device const float *)(x[j] + k*args.nb10));
        }
    }
    #pragma unroll
    for (uint j = 0; j < N; ++j) {
        const float sum = simd_sum(acc[j]);
        if (!lane && N*pos.y+j < count) {
            dst[(N*pos.y+j)*args.ne01 + row] = sum;
        }
    }
}

template [[host_name("kernel_bit_linear_f16")]] kernel decltype(kernel_bit_linear<half, 1>) kernel_bit_linear<half, 1>;
template [[host_name("kernel_bit_linear_f32")]] kernel decltype(kernel_bit_linear<float, 1>) kernel_bit_linear<float, 1>;
template [[host_name("kernel_bit_linear_f16_4")]] kernel decltype(kernel_bit_linear<half, 4>) kernel_bit_linear<half, 4>;
template [[host_name("kernel_bit_linear_f32_4")]] kernel decltype(kernel_bit_linear<float, 4>) kernel_bit_linear<float, 4>;

// One SIMD group per routed output. Each lane owns two groups of four trits.
// Mask the activation and flip its IEEE sign bit. Only scales need multiplies.
inline float pups_sum4(float4 x, uint nz, uint neg, uint code) {
    constexpr float levels[] = { PUPS_LEVELS };
    const uint4 bits = uint4(1, 2, 4, 8);
    const uint4 signs = select(uint4(0), uint4(0x80000000u), (bits & neg) != 0);
    const float4 v = select(float4(0), as_type<float4>(as_type<uint4>(x) ^ signs), (bits & nz) != 0);
    const float step = 1.0f + levels[code] * rsqrt(float(max(1u, popcount(nz & 15u))));
    return ((v.x + v.y) + (v.z + v.w)) * step;
}

void pups_id(
        ggml_metal_kargs_mul_mv args,
        device const char * w,
        device const char * x,
        device char * dst,
        threadgroup char *,
        uint3 pos,
        ushort,
        ushort lane,
        ushort sg) {
    const uint row = FC_mul_mv_nsg*pos.x + sg;
    if (row >= uint(args.ne01)) {
        return;
    }
    device const block_pups * blocks = (device const block_pups *)(w + row*args.nb01);
    device const packed_float4 * input = (device const packed_float4 *)x;
    float acc = 0;
    for (int b = 0; b < args.ne00/256; ++b) {
        const uint nz = blocks[b].nz[lane];
        const uint neg = blocks[b].neg[lane];
        const uint codes = blocks[b].ratio[lane/2] >> (4*(lane%2));
        const uint i = b*64 + 2*lane;
        const float lo = pups_sum4(input[i], nz, neg, codes & 3);
        const float hi = pups_sum4(input[i+1], nz >> 4, neg >> 4, (codes >> 2) & 3);
        acc += (lo + hi)*blocks[b].d;
    }
    acc = simd_sum(acc);
    if (!lane) {
        ((device float *)dst)[row] = acc;
    }
}

template [[host_name("kernel_mul_mv_id_pups_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<pups_id>;
template [[host_name("kernel_mul_mv_id_f32_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<bfloat, float>>>;
#endif
template [[host_name("kernel_mul_mv_id_f32_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32_4")]]  kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<bfloat, float>>>;
#endif

template [[host_name("kernel_mul_mv_id_q8_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0>>>;

template [[host_name("kernel_mul_mv_id_q1_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0>>>;
template [[host_name("kernel_mul_mv_id_q2_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0>>>;
template [[host_name("kernel_mul_mv_id_q4_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0>>>;
template [[host_name("kernel_mul_mv_id_q4_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1>>>;
template [[host_name("kernel_mul_mv_id_q5_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0>>>;
template [[host_name("kernel_mul_mv_id_q5_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1>>>;

template [[host_name("kernel_mul_mv_id_mxfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4>>>;
template [[host_name("kernel_mul_mv_id_nvfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_nvfp4_f32_impl<N_R0_NVFP4>>>;

template [[host_name("kernel_mul_mv_id_q2_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_K_f32_impl   <N_R0_Q2_K>>>;
template [[host_name("kernel_mul_mv_id_q3_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q3_K_f32_impl   <N_R0_Q3_K>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q4_K_f32_impl   <N_R0_Q4_K>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q5_K_f32_impl   <N_R0_Q5_K>>>;
template [[host_name("kernel_mul_mv_id_q6_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q6_K_f32_impl   <N_R0_Q6_K>>>;
template [[host_name("kernel_mul_mv_id_iq1_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq1_m_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_m_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq4_nl_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_nl_f32_impl <N_R0_IQ4_NL>>>;
template [[host_name("kernel_mul_mv_id_iq4_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_xs_f32_impl <N_R0_IQ4_XS>>>;
template [[host_name("kernel_mul_mv_id_tq1_0_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_tq1_0_f32_impl  <N_R0_TQ1_0>>>;
template [[host_name("kernel_mul_mv_id_tq2_0_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_tq2_0_f32_impl  <N_R0_TQ2_0>>>;

// Each SIMD group reduces four rows of a 48-channel FP16 gate. The
// lane reduction order is the same for a single token and a group of four.
template<ushort tokens>
kernel void kernel_tq1_bit_gate_impl(
        device const half4 * weights,
        device const float4 * x,
        device float * out,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = (group.x*4 + sg)*4;
    const uint first = group.y*tokens;
    weights += row*1280;
    x += first*1280;
    float sums[tokens][4] = {};
    #pragma unroll 4
    for (ushort i = lane; i < 1280; i += 32) {
        float4 values[tokens];
        FOR_UNROLL (short c = 0; c < tokens; ++c) {
            values[c] = float4(half4(x[c*1280 + i]));
        }
        FOR_UNROLL (short r = 0; r < 4; ++r) {
            const float4 w = float4(weights[r*1280 + i]);
            FOR_UNROLL (short c = 0; c < tokens; ++c) {
                sums[c][r] += dot(values[c], w);
            }
        }
    }
    FOR_UNROLL (short c = 0; c < tokens; ++c) {
        FOR_UNROLL (short r = 0; r < 4; ++r) {
            const float result = simd_sum(sums[c][r]);
            if (lane == 0) {
                out[(first + c)*48 + row + r] = result;
            }
        }
    }
}

typedef decltype(kernel_tq1_bit_gate_impl<1>) kernel_tq1_bit_gate_t;
template [[host_name("kernel_tq1_bit_gate")]]   kernel kernel_tq1_bit_gate_t kernel_tq1_bit_gate_impl<1>;
template [[host_name("kernel_tq1_bit_gate_4")]] kernel kernel_tq1_bit_gate_t kernel_tq1_bit_gate_impl<4>;

// Transpose 256 GGUF blocks per threadgroup. Each thread reads one
// complete block, then writes the codes for four rows in contiguous runs.
// One 7-bit code represents four trits. The eighth 28-bit word is split
// across the high nibbles of the first seven words.
kernel void kernel_tq1_lut_weights(
        device const block_tq1_0 * src,
        device uint * dst,
        constant uint2 & shape,
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint rows = shape.y;
    const uint nb = shape.x/rows;
    const uint ib = group/(rows/256);
    const uint tile = group%(rows/256)/4;
    const ushort lane = tid%64;
    const ushort r = tid/64;
    const uint slot = group%4*64 + lane;
    const uint row = tile*1024 + (slot/128)*512 + r*128 + slot%128;
    device const block_tq1_0 & b = src[row*nb + ib];
    threadgroup uint codes[64][64];
    FOR_UNROLL (short piece = 0; piece < 16; ++piece) {
        codes[piece/2*8 + 2*r + piece%2][lane] = tq1_pack_word<true>(b, piece);
    }
    ((device half *) (dst + shape.x*14))[ib*rows + row] = b.d;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (ushort i = 0; i < 2; ++i) {
        const uint step = r + 4*i;
        const uint tail = codes[8*step + 7][lane];
        const uint offset = ((tile*nb + ib)*8 + step)*7*256 + slot;
        FOR_UNROLL (ushort j = 0; j < 7; ++j) {
            const uint high = (tail >> (4*j)) & 15u;
            dst[offset + j*256] = codes[8*step + j][lane] | (high << 28);
        }
    }
}

// A four-trit code k in [0,39] has two slots, k and 80 + tq1_lut_peer(k).
// Its sign reversal (80 - k) uses 79 - k. Slot 120 is the all-zero code.
// The XOR changes only the three bank bits, so the second address is
// unique and the same function also recovers k from the copy's offset.
inline uint tq1_lut_peer(uint k) {
    return k ^ (2u + k/8);
}

// Assign all four lookups in a word at once. The 32 lanes are partitioned
// into four sets of eight banks. Each set solves one independent table.
// Repeated reads of a value use the same address throughout the SIMD group.
inline uint tq1_balance_word(uint word, ushort lane) {
    uint keys[4];
    uint3 seen = 0;
    FOR_UNROLL (ushort j = 0; j < 4; ++j) {
        const uint code = (word >> (7*j)) & 127u;
        const uint key = code == 40 ? 80 : code - uint(code > 40);
        keys[j] = key;
        const uint bit = 1u << (key%32);
        const uint3 present = simd_or(uint3(key < 32 ? bit : 0,
                                           key >= 32 && key < 64 ? bit : 0,
                                           key >= 64 ? bit : 0));
        if (lane/8 == j) {
            seen = present;
        }
    }

    // Count distinct keys for this bank. Key 80 and its physical address
    // 120 both use bank zero. Positions 0..4 of state denote occupied
    // primary slots and 5..9 denote copies. The high half counts all reads.
    const uint3 bits = (seen >> (lane%8)) & 0x01010101u;
    const uint mask = bits.x | (bits.y << 1) | (bits.z << 2);
    const uint primary = (mask & 1) | ((mask >> 7) & 2) | ((mask >> 14) & 4) |
                         ((mask >> 21) & 8) | ((mask & 2) << 3);
    uint state = (popcount(mask) << 16) | primary;

    // Each step pairs disjoint banks. Move a value only if this reduces
    // the difference in load. On the reverse pass a bank can also send
    // a copy back. Both endpoints prefer moving the primary when possible.
    FOR_UNROLL (ushort pass = 0; pass < 2; ++pass) {
        FOR_UNROLL (ushort j = 0; j < 5; ++j) {
            const ushort i = pass ? 4 - j : j;
            const uint peer = simd_shuffle_xor(state, i + 2);
            const int delta = int(state >> 16) - int(peer >> 16);
            const uint orig = 1u << i;
            const uint copy = orig << 5;
            const uint send = state & (orig | copy);
            const uint take = peer  & (orig | copy);
            const uint debit  = (1u << 16) + (!pass || (send & orig) ? orig : copy);
            const uint credit = (1u << 16) + (!pass || (take & orig) ? copy : orig);
            state = select(state, state - debit,  delta >  1 && send != 0);
            state = select(state, state + credit, delta < -1 && take != 0);
        }
    }
    uint packed = 0;
    FOR_UNROLL (ushort j = 0; j < 4; ++j) {
        const uint key = keys[j];
        const uint owner = simd_shuffle(state, ushort(8*j + key%8));
        const bool moved = key < 40 && !(owner & (1u << (key/8)));
        const uint slot = moved ? 80 + tq1_lut_peer(key) : (key == 80 ? 120 : key);
        packed |= slot << (7*j);
    }
    return packed;
}

// Eight 32-bit words contain the original 32 seven-bit lookups. The
// eighth word travels in the high nibbles of the first seven. The new
// addresses fit in the same bits, so each cached block still uses 58 bytes.
kernel void kernel_tq1_lut_balance_121(
        device uint * codes,
        constant uint2 & shape,
        uint gid [[thread_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (gid/2 >= shape.x) {
        return;
    }
    codes += gid/256*7*256 + gid%256;
    uint words[8] = {};
    FOR_UNROLL (short j = 0; j < 7; ++j) {
        words[j] = codes[j*256];
        words[7] |= (words[j] >> 28) << (4*j);
    }
    #pragma unroll 4
    for (short j = 0; j < 8; ++j) {
        words[j] = tq1_balance_word(words[j], lane);
    }
    FOR_UNROLL (short j = 0; j < 7; ++j) {
        codes[j*256] = words[j] | ((words[7] >> (4*j)) << 28);
    }
}

// Each thread stores two rows, 256 channels per row. For each 32-channel
// group, the sixteen seven-bit indices occupy three words and one half-word.
// Arrange them in the same order as the lanes of the popcount kernel.
kernel void kernel_tq1_ordered_weights(
        device const block_tq1_0 * src,
        device uint * dst,
        constant uint2 & shape,
        uint id [[thread_position_in_grid]]) {
    const uint rows = shape.y;
    const uint nb = shape.x/rows;
    const uint row = (id%(rows/2))/256*512 + id%256;
    const uint ib = id/(rows/2);
    const uint parts = shape.x*4;
    device const block_tq1_0 & a = src[row*nb + ib];
    device const block_tq1_0 & b = src[(row + 256)*nb + ib];
    for (ushort j = 0; j < 8; ++j) {
        const uint p = tq1_pack_word<true>(a, 2*j);
        const uint q = tq1_pack_word<true>(a, 2*j + 1);
        const uint r = tq1_pack_word<true>(b, 2*j);
        const uint s = tq1_pack_word<true>(b, 2*j + 1);
        const uint step = row/512*nb*8 + (ib%4*8 + j)*(nb/4) + ib/4;
        const uint ix = step*256 + id%256;
        ((device uint2 *)dst)[ix] = uint2(p | (s << 28), q | ((s >> 4) << 28));
        dst[2*parts + ix] = r | ((s >> 8) << 28);
        ((device ushort *)(dst + 3*parts))[ix] = ushort(s >> 12);
    }
    device half * scales = (device half *)(dst + shape.x*14);
    scales[ib*rows + row] = a.d;
    scales[ib*rows + row + 256] = b.d;
}

// Four independent pairs of Q8 tokens travel in a uint4. Each word holds
// two signed values a and b as a + 65536*b modulo 2^32. Bias a pairwise
// sum by 254 in each half. Each half then holds [0, 508], and a complete
// 256-channel dot fits in [0, 65024]. No carry crosses the token boundary.
inline void tq1_store_pairs(device uint4 * dst, ushort tid, uint4 a, uint4 b, float4 s0, float4 s1) {
    // Generate indices 0..40. The low pair uses all nine possibilities,
    // the high pair only its first five. The final two scales and two
    // padding vectors give a stride of 64*14 + 4 = 900 uint4 values.
    if (tid == 0) {
        dst[896] = as_type<uint4>(select(float4(0), 1.0f/s0, s0 != 0.0f));
        dst[897] = as_type<uint4>(select(float4(0), 1.0f/s1, s1 != 0.0f));
    }
    constexpr uint bias = 254u*0x10001u;
    dst += (tid/2)*14 + (tid%2)*9;
    dst[0] = bias - a - b;
    dst[1] = bias     - b;
    dst[2] = bias + a - b;
    dst[3] = bias - a;
    dst[4] = uint4(bias);
    if (tid%2 != 0) {
        return;
    }
    dst[5] = bias + a;
    dst[6] = bias - a + b;
    dst[7] = bias     + b;
    dst[8] = bias + a + b;
}

// Four lanes of data per thread span all 1,024 channels of one token
// across eight SIMD groups. Use the same FP32 butterfly order as the
// scalar transform. No product may be contracted into the first add.
inline float4 tq1_fwht_channels(float4 v, threadgroup float4 * tile, ushort tid, ushort lane) {
    v = simd_shuffle(v, lane);
    const float4 a = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(a.xy + a.zw, a.xy - a.zw);
    FOR_UNROLL (ushort i = 1; i < 32; i *= 2) {
        const float4 w = simd_shuffle_xor(v, i);
        v = (lane & i) ? w - v : w + v;
    }
    tile[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ushort p = tid/256*256 + tid%8*32 + tid/8%32;
    v = tile[p];
    FOR_UNROLL (ushort i = 1; i < 8; i *= 2) {
        const float4 w = simd_shuffle_xor(v, i);
        v = (lane & i) ? w - v : w + v;
    }
    tile[p] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tile[tid];
}

inline float4 tq1_recurrent_gate(
        device const float4 * x, device const float4 * y,
        float4 gain, uint pos, float eps, ushort lane) {
    const float4 a = x[pos];
    const float4 z = y[pos];
    const float scale = 1.0f/sqrt(simd_sum(dot(a, a))/128.0f + eps);
    const float4 scaled = simd_shuffle(a*scale, lane);
    const float4 norm = simd_shuffle(scaled*gain, lane);
    const float4 gate = simd_shuffle(z/(1.0f + exp(-z)), lane);
    return (norm*gate)*(1.0f/32.0f);
}

inline float tq1_abs_max4(float4 x) {
    const float2 m = max(abs(x.xy), abs(x.zw));
    return max(m.x, m.y);
}

// Produce four adjacent Q8 blocks for eight tokens. Keeping the signed
// transform here avoids a separate pass over 6,144 floats per token.
template<bool save>
kernel void kernel_tq1_lut_recurrent(
        device const float4 * x,
        device const float4 * gain,
        device const float4 * y,
        device const float4 * signs,
        device uint4 * dst,
        constant float & eps,
        device const float4 * key,
        device const float4 * val,
        device const float4 * g,
        device const float4 * beta,
        device float4 * pk,
        device float4 * pv,
        device float4 * pg,
        device float4 * pb,
        constant uint2 & info,
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint head = group.x*8 + sg%8;
    const uint pos = (head/3 + (head%3)*16)*32 + lane;
    const uint first = group.y*8 + 2*(tid/256);
    const uint even = min(first, info.y - 1);
    const uint odd  = min(first + 1, info.y - 1);
    const float4 weight = gain[lane];
    const float4 sign = signs[group.x*256 + tid%256];
    threadgroup float4 tile[1024];
    threadgroup float2 peaks[32];

    float4 a = tq1_recurrent_gate(x, y, weight, pos + even*1536, eps, lane);
    a = tq1_fwht_channels(a, tile, tid, lane)*sign;
    float4 b = tq1_recurrent_gate(x, y, weight, pos + odd*1536, eps, lane);
    b = tq1_fwht_channels(b, tile, tid, lane)*sign;

    // Each block spans two heads in the restored order.
    const float2 peak = simd_max(float2(tq1_abs_max4(a), tq1_abs_max4(b)));
    if (lane == 0) {
        peaks[sg] = peak;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 m = max(peak, peaks[sg^1]);
    const float2 s = select(float2(0), 127.0f/m, m != 0.0f);
    threadgroup uint4 * q = (threadgroup uint4 *) tile;
    q[tid] = uint4(int4(rint(a*s.x))) + (uint4(int4(rint(b*s.y))) << 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 512) {
        const ushort ib = tid/128;
        const ushort pair = tid%128;
        float4 s0 = 0.0f;
        float4 s1 = 0.0f;
        if (pair == 0) {
            FOR_UNROLL (ushort j = 0; j < 4; ++j) {
                const ushort i = 8*j + ib*2;
                const float2 d = max(peaks[i], peaks[i + 1]);
                const float2 norm = select(float2(0), 127.0f/d, d != 0.0f);
                s0[j] = norm.x;
                s1[j] = norm.y;
            }
        }
        // Transpose from four adjacent channels to four token pairs.
        const threadgroup uint2 * p = (threadgroup uint2 *) q + tid;
        const uint2 v0 = p[0], v1 = p[512], v2 = p[1024], v3 = p[1536];
        const uint4 lo = uint4(v0.x, v1.x, v2.x, v3.x);
        const uint4 hi = uint4(v0.y, v1.y, v2.y, v3.y);
        tq1_store_pairs(dst + ((group.y*6 + group.x)*4 + ib)*900, pair, lo, hi, s0, s1);
    }

    if (save) {
        // The input views already start at the retained suffix. Distribute
        // its writes independently of the eight-token projection tiles.
        const uint stride = (info.y + 7)/8;
        const uint i = group.x*256 + tid%256;
        for (uint c = group.y + tid/256*stride; c < info.x; c += stride*4) {
            if (i < 512) {
                pk[c*512 + i] = key[c*512 + i];
            }
            pv[c*1536 + i] = val[c*2560 + i];
            if (i < 12) {
                pg[c*12 + i] = g[c*12 + i];
                pb[c*12 + i] = beta[c*12 + i];
            }
        }
    }
}

typedef decltype(kernel_tq1_lut_recurrent<false>) tq1_lut_recurrent_t;
template [[host_name("kernel_tq1_lut_recurrent")]]      kernel tq1_lut_recurrent_t kernel_tq1_lut_recurrent<false>;
template [[host_name("kernel_tq1_lut_recurrent_save")]] kernel tq1_lut_recurrent_t kernel_tq1_lut_recurrent<true>;

kernel void kernel_tq1_lut_input(
        device const float2 * x,
        device uint4 * dst,
        constant uint4 & shape,
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint nb = shape.x;
    const uint off = (group.y*8*nb + group.x)*128 + tid;
    float4 even0, even1, odd0, odd1;
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        // The final tile may have fewer than eight valid tokens.
        // Duplicate the last input for inactive lanes and skip their stores.
        const uint last = shape.z - group.y*8 - 1;
        const float2 e = x[off + min(uint(2*j), last)*nb*128];
        const float2 o = x[off + min(uint(2*j + 1), last)*nb*128];
        even0[j] = e.x;
        even1[j] = e.y;
        odd0[j]  = o.x;
        odd1[j]  = o.y;
    }
    threadgroup float4 mx[8];
    const float4 local0 = simd_max(max(abs(even0), abs(even1)));
    const float4 local1 = simd_max(max(abs(odd0), abs(odd1)));
    if (lane == 0) {
        mx[sg] = local0;
        mx[4 + sg] = local1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 d0 = simd_max(mx[lane%4]);
    const float4 d1 = simd_max(mx[4 + lane%4]);
    const float4 s0 = select(float4(0), 127.0f/d0, d0 != 0.0f);
    const float4 s1 = select(float4(0), 127.0f/d1, d1 != 0.0f);
    const uint4 a = uint4(int4(rint(even0*s0))) + (uint4(int4(rint(odd0*s1))) << 16);
    const uint4 b = uint4(int4(rint(even1*s0))) + (uint4(int4(rint(odd1*s1))) << 16);

    tq1_store_pairs(dst + (group.y*nb + group.x)*900, tid, a, b, s0, s1);
}

// Pack a private SwiGLU or attention gate directly into the eight-token
// lookup layout. Keep both the butterfly and quantization in the same
// threadgroup so the full-width intermediate never goes to device memory.
template<bool attention>
inline float tq1_gate_sample(device const float * x, device const float * y, uint i, uint c, ushort lane) {
    if (attention) {
        const float z = y[c*12288 + (i/256)*512 + i%256];
        const float gate = simd_shuffle(1.0f/(1.0f + exp(-z)), lane);
        return x[c*6144 + i]*gate*(1.0f/32.0f);
    }
    const uint k = c*17408 + i;
    const float a = x[k];
    const float gate = a/(1.0f + exp(-a));
    return gate*y[k]*(1.0f/32.0f);
}

template<bool attention>
kernel void kernel_tq1_lut_gate(
        device const float * x,
        device const float * y,
        device const float * signs,
        device uint4 * dst,
        constant uint4 & shape,
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 tile[1024];
    threadgroup float4 mx[64];
    const uint idx = group.x*1024 + tid;
    float4 a, b;
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        const uint c = group.y*8 + 2*j;
        a[j] = tq1_gate_sample<attention>(x, y, idx, min(c,     shape.z - 1), lane);
        b[j] = tq1_gate_sample<attention>(x, y, idx, min(c + 1, shape.z - 1), lane);
    }
    const float4 even = tq1_fwht_tile(a, tile, tid, lane, sg)*signs[idx];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 odd = tq1_fwht_tile(b, tile, tid, lane, sg)*signs[idx];
    const float4 local0 = simd_max(abs(even));
    const float4 local1 = simd_max(abs(odd));
    if (lane == 0) {
        mx[sg] = local0;
        mx[32 + sg] = local1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ushort j = sg/8*8 + lane%8;
    const float4 d0 = simd_max(mx[j]);
    const float4 d1 = simd_max(mx[32 + j]);
    const float4 s0 = select(float4(0), 127.0f/d0, d0 != 0.0f);
    const float4 s1 = select(float4(0), 127.0f/d1, d1 != 0.0f);
    const uint4 lo = uint4(int4(rint(even*s0))) + (uint4(int4(rint(odd*s1))) << 16);
    const uint4 hi = simd_shuffle_xor(lo, 1);
    if (tid%2 == 0) {
        dst += (group.y*shape.x + group.x*4 + tid/256)*900;
        tq1_store_pairs(dst, tid%256/2, lo, hi, s0, s1);
    }
}

typedef decltype(kernel_tq1_lut_gate<false>) kernel_tq1_lut_gate_t;
template [[host_name("kernel_tq1_lut_swiglu")]] kernel kernel_tq1_lut_gate_t kernel_tq1_lut_gate<false>;
template [[host_name("kernel_tq1_lut_attn")]]   kernel kernel_tq1_lut_gate_t kernel_tq1_lut_gate<true>;

// Build 81 sums from 14 pair sums. Short blocks use every other
// uint2 of an eight-position tile. Both paths alternate two tables.
// The balanced layout has 40 duplicate slots and a fixed bias at 120.
template<ushort stride, bool balanced, typename V>
inline void tq1_fill_lut(device const V * input,
        threadgroup V (&table)[8][balanced ? 121 : 81], ushort step, ushort tid) {
    constexpr ushort span = balanced ? 64 : 128;
    constexpr ushort count = balanced ? 40 : 41;
    const ushort lane = tid%span;
    if (lane < count) {
        FOR_UNROLL (short j = 0; j < span/32; ++j) {
            const ushort sub = balanced ? 4*j + tid/64 : j + tid/128*4;
            const ushort off = (step + sub)*14;
            const ushort neg = balanced ? 79 - lane : 80 - lane;
            // Sign reversal maps each biased sum to 1016 minus that
            // sum, with no borrow between the two halves.
            const V v = input[(off + lane%9)*stride] + input[(off + 9 + lane/9)*stride];
            table[sub][lane] = v;
            if (balanced) {
                table[sub][80 + tq1_lut_peer(lane)] = v;
            }
            table[sub][neg] = V(1016u*0x10001u) - v;
        }
    }
}

template<bool balanced, typename V>
inline void tq1_add_lut(thread uint (&pack)[8], threadgroup V (&table)[8][balanced ? 121 : 81], thread V (&sum)[4]) {
    FOR_UNROLL (short i = 0; i < 7; ++i) {
        pack[7] |= (pack[i] >> 28) << (4*i);
    }
    constexpr bool by_table = balanced && sizeof(V) == sizeof(uint4);
    FOR_UNROLL (short k = 0; k < 32; ++k) {
        const short r = by_table ? k%4 : k/8;
        const short j = by_table ? k/4 : k%8;
        const uint index = (pack[2*r + j/4] >> (7*(j%4))) & 127u;
        sum[r] += table[j][index];
    }
}

// A threadgroup shares the same eight-token tables across 1024 rows.
// Two pairs of trits form an 81-way index. The integer dot product uses
// shifts, masks, table reads and additions. Scale once per 256 inputs.
template<bool balanced>
[[max_total_threads_per_threadgroup(512)]]
kernel void kernel_tq1_lut4_8_impl(
        device const uint * codes,
        device const uint4 * input,
        device float * dst,
        constant uint4 & shape,
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint nb = shape.x;
    const uint rows = shape.y;
    const uint tile = shape.w ? group.y : group.x/4;
    const uint unit = shape.w ? group.x : group.y*4 + group.x%4;
    if (unit*8 >= shape.z) {
        return;
    }
    const ushort lane = tid%128;
    const ushort part = tid/128;
    const uint row = tile*1024 + part*512 + lane;
    device const half * scales = (device const half *) (codes + rows*nb*14) + row;
    codes += tile*nb*14*1024 + tid;
    input += unit*nb*900;

    threadgroup uint4 table[2][8][balanced ? 121 : 81];
    if (balanced && tid < 16) {
        table[tid/8][tid%8][120] = uint4(508u*0x10001u);
    }
    float4 even[4] = {};
    float4 odd[4] = {};
    for (uint ib = 0; ib < nb; ++ib) {
        uint4 sum[4] = {};
        #pragma unroll 1
        for (short step = 0; step < 64; step += 8) {
            const ushort buf = step/8%2;
            tq1_fill_lut<1, balanced>(input, table[buf], step, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint pack[8] = {};
            FOR_UNROLL (short i = 0; i < 7; ++i) {
                pack[i] = codes[(step/8*7 + i)*256];
            }
            tq1_add_lut<balanced>(pack, table[buf], sum);
        }
        const float4 s0 = as_type<float4>(input[896]);
        const float4 s1 = as_type<float4>(input[897]);
        FOR_UNROLL (short r = 0; r < 4; ++r) {
            const int4 lo = int4(sum[r] & 65535u) - 32512;
            const int4 hi = int4(sum[r] >> 16) - 32512;
            const float wd = float(scales[r*128]);
            even[r] += float4(lo)*(wd*s0);
            odd[r]  += float4(hi)*(wd*s1);
        }
        codes += 14*1024;
        input += 900;
        scales += rows;
    }
    FOR_UNROLL (short r = 0; r < 4; ++r) {
        FOR_UNROLL (short j = 0; j < 4; ++j) {
            const uint token = unit*8 + 2*j;
            if (token < shape.z) {
                dst[token*rows + row + r*128] = even[r][j];
            }
            if (token + 1 < shape.z) {
                dst[(token + 1)*rows + row + r*128] = odd[r][j];
            }
        }
    }
}

typedef decltype(kernel_tq1_lut4_8_impl<false>) tq1_lut4_8_t;
template [[host_name("kernel_tq1_lut4_8")]] kernel tq1_lut4_8_t kernel_tq1_lut4_8_impl<false>;
template [[host_name("kernel_tq1_lut4_8_balanced")]] kernel tq1_lut4_8_t kernel_tq1_lut4_8_impl<true>;

// A short prompt has too few token tiles to fill the GPU. Let groups
// process independent 256-channel blocks and store exact integer sums.
// The second pass scales those sums in the same order as the long kernel.
template<bool balanced>
[[max_total_threads_per_threadgroup(balanced ? 768 : 1024)]]
kernel void kernel_tq1_lut4_blocks_impl(
        device const uint * codes,
        device const uint2 * input,
        device uint2 * partials,
        constant uint4 & shape,
        uint3 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint nb = shape.x;
    const uint rows = shape.y;
    const uint unit = group.x;
    const uint tile = group.y;
    const uint ib = group.z;
    const ushort lane = tid%128;
    const ushort part = tid/128;
    const uint row = tile*1024 + part*512 + lane;
    input += (unit/2*nb + ib)*1800 + unit%2;
    codes += (tile*nb + ib)*14*1024 + tid;
    threadgroup uint2 table[2][8][balanced ? 121 : 81];
    if (balanced && tid < 16) {
        table[tid/8][tid%8][120] = uint2(508u*0x10001u);
    }
    uint2 sum[4] = {};
    #pragma unroll 1
    for (ushort step = 0; step < 8; ++step) {
        uint pack[8] = {};
        FOR_UNROLL (short i = 0; i < 7; ++i) {
            pack[i] = codes[(step*7 + i)*256];
        }
        tq1_fill_lut<2, balanced>(input, table[step%2], step*8, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tq1_add_lut<balanced>(pack, table[step%2], sum);
    }
    FOR_UNROLL (short r = 0; r < 4; ++r) {
        partials[(unit*nb + ib)*rows + row + r*128] = sum[r];
    }
}

typedef decltype(kernel_tq1_lut4_blocks_impl<false>) tq1_lut4_blocks_t;
template [[host_name("kernel_tq1_lut4_blocks")]] kernel tq1_lut4_blocks_t kernel_tq1_lut4_blocks_impl<false>;
template [[host_name("kernel_tq1_lut4_blocks_balanced")]] kernel tq1_lut4_blocks_t kernel_tq1_lut4_blocks_impl<true>;

kernel void kernel_tq1_lut4_reduce(
        device const uint * codes,
        device const uint2 * input,
        device const uint2 * partials,
        device float * dst,
        constant uint4 & shape,
        uint2 gid [[thread_position_in_grid]]) {
    const uint nb = shape.x;
    const uint rows = shape.y;
    const uint unit = gid.y;
    const uint row = gid.x;
    device const half * scales = (device const half *)(codes + nb*rows*14) + row;
    input += unit/2*nb*1800 + unit%2;
    partials += unit*nb*rows + row;
    float2 even = 0.0f;
    float2 odd = 0.0f;
    #pragma unroll 4
    for (uint ib = 0; ib < nb; ++ib) {
        const uint2 v = partials[ib*rows];
        const float d = float(scales[ib*rows]);
        const float2 s0 = as_type<float2>(input[ib*1800 + 1792]);
        const float2 s1 = as_type<float2>(input[ib*1800 + 1794]);
        const float2 lo = float2(int2(v & 65535u) - 32512);
        const float2 hi = float2(int2(v >> 16) - 32512);
        even = fma(lo*s0, float2(d), even);
        odd  = fma(hi*s1, float2(d), odd);
    }
    FOR_UNROLL (short j = 0; j < 2; ++j) {
        const uint token = unit*4 + 2*j;
        if (token < shape.z) {
            dst[token*rows + row] = even[j];
        }
        if (token + 1 < shape.z) {
            dst[(token + 1)*rows + row] = odd[j];
        }
    }
}

// Preserve the 32-channel partials of kernel_mul_mv_tq1_popcount. Compute
// the 32 lane sums for two rows and four tokens, then combine adjacent
// pairs as in the M1 Max SIMD sum. Keep one partial at each tree level.
[[max_total_threads_per_threadgroup(256)]]
kernel void kernel_tq1_lut4_ordered(
        device const uint * codes,
        device const uint2 * input,
        device float * dst,
        constant uint4 & shape,
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint nb = shape.x;
    const uint rows = shape.y;
    const uint tile = shape.w ? group.y : group.x/4;
    const uint unit = shape.w ? group.x : group.y*4 + group.x%4;
    if (unit*4 >= shape.z) {
        return;
    }

    const uint row = tile*512 + tid;
    const uint parts = nb*rows*4;
    const uint stride = nb/4;
    const ushort idx = tid%128;
    device const half * scales = (device const half *)(codes + rows*nb*14) + row;
    // Each pair of groups reads the two halves of one eight-token tile.
    input += unit/2*nb*1800 + unit%2;
    threadgroup uint2 table[2][8][81];
    float2 partials[5][2][2] = {};
    float2 sum[2][2];

    #pragma unroll 1
    for (ushort branch = 0; branch < 32; ++branch) {
        FOR_UNROLL (short r = 0; r < 2; ++r) {
            sum[r][0] = float2(0);
            sum[r][1] = float2(0);
        }
        #pragma unroll 1
        for (uint pos = 0; pos < stride; ++pos) {
            const uint ib = branch/8 + 4*pos;
            const uint step = branch*stride + pos;
            const ushort buf = step%2;
            device const uint2 * src = input + ib*1800;
            if (idx < 41) {
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    const ushort sub = j*2 + tid/128;
                    const ushort off = (branch%8*8 + sub)*14;
                    const uint2 v = src[(off + idx%9)*2] + src[(off + 9 + idx/9)*2];
                    table[buf][sub][idx]      = v;
                    table[buf][sub][80 - idx] = uint2(1016u*0x10001u) - v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float2 s0 = as_type<float2>(src[1792]);
            const float2 s1 = as_type<float2>(src[1794]);
            const uint ix = (tile*nb*8 + step)*256 + tid;
            const uint2 a = ((device const uint2 *)codes)[ix];
            const uint b = codes[2*parts + ix];
            const uint top = ((device const ushort *)(codes + 3*parts))[ix];
            const uint c = (a.x >> 28) | ((a.y >> 28) << 4) | ((b >> 28) << 8) | (top << 12);

            FOR_UNROLL (short r = 0; r < 2; ++r) {
                const uint2 w = r == 0 ? a : uint2(b, c);
                const float d = float(scales[ib*rows + r*256]);
                uint2 packed = 0;
                FOR_UNROLL (short j = 0; j < 8; ++j) {
                    packed += table[buf][j][(w[j/4] >> (7*(j%4))) & 127u];
                }
                // Eight table entries contribute a bias of 8*508 per token.
                sum[r][0] += float2(int2(packed & 65535u) - 4064)*(d*s0);
                sum[r][1] += float2(int2(packed >> 16) - 4064)*(d*s1);
            }
        }
        FOR_UNROLL (ushort level = 0; level < 5; ++level) {
            if ((branch & (1u << level)) == 0) {
                FOR_UNROLL (short r = 0; r < 2; ++r) {
                    partials[level][r][0] = sum[r][0];
                    partials[level][r][1] = sum[r][1];
                }
                break;
            }
            // Multiplication by one is exact. An explicit fma makes each
            // pairwise sum a single rounding step in the decoder's tree.
            FOR_UNROLL (short r = 0; r < 2; ++r) {
                sum[r][0] = fma(float2(1.0f), partials[level][r][0], sum[r][0]);
                sum[r][1] = fma(float2(1.0f), partials[level][r][1], sum[r][1]);
            }
        }
    }
    FOR_UNROLL (short r = 0; r < 2; ++r) {
        FOR_UNROLL (short j = 0; j < 2; ++j) {
            const uint token = unit*4 + 2*j;
            if (token < shape.z) {
                dst[token*rows + row + r*256] = sum[r][0][j];
            }
            if (token + 1 < shape.z) {
                dst[(token + 1)*rows + row + r*256] = sum[r][1][j];
            }
        }
    }
}

// kernels_rows.cuh - the power kernel of the rows add-on of fqgpu (PLAN_ROWS_V2 section 4.1, 2026-12-12).
//
// k_power_rows<MASK> is a copy of the body of k_power<MASK, false> of kernels.cuh (residues, family fault hooks, M61
// checksums, hit test, hit buffer: the same statements in the same order) followed, for every prime, by the rows block
// fq_rows_prime<MASK> of rows_dev.cuh (the function gate R0 tested): t_b, the residue guard, q_b by M3, the filter
// above 2^32 and the exact loop with the selection and rule R5f. The rows block reads r[] AFTER the frozen fault hook,
// so the residue fault of gate E6(a) reaches the guard. Per block: the four checksum partials in rs_part[4 blockIdx + j]
// as k_power, and the number of primes that took the exact path in rx_part[blockIdx].
// The frozen k_power and every frozen header stay untouched: a run with --rows off launches exactly the frozen kernels.
// Instantiated for all 15 base masks by the dispatch switch of fqgpu.cu (Engine::power_rows).
// Verification discipline: exact integer arithmetic; gates R1 (records against the brute force by the definitions),
// R3 (planted faults), R5 (family lines byte-identical to the frozen build with rows off and on).
#pragma once
#include "kernels.cuh"
#include "rows_dev.cuh"

template <int MASK>
__global__ void k_power_rows(const u64* primes, u64 n, u64* rs_part, u64* hitbuf, u32* hitcnt, u32 hitcap,
                             FqFault fault, const FqRow* table, int filter_mode, FqSel sel, FqRowFault rf, u64* rec,
                             u32* reccnt, u32 reccap, u64* rx_part, u32* rbad, u64* rbad_p) {
    __shared__ u64 red[FQ_TPB_MAX];
    const u32 tid = threadIdx.x, T = blockDim.x;
    u64 acc[4] = {0, 0, 0, 0};
    u64 rx = 0;
    for (u64 i = (u64)blockIdx.x * T + tid; i < n; i += (u64)gridDim.x * T) {
        const u64 p = primes[i];
        u64 r[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        fq_family_residues<MASK>(p, r);
        if (fault.kind == 2 && p == fault.p) {   // constant indices only, so r stays in registers
            if (fault.base_idx == 0) r[0] ^= 1;
            else if (fault.base_idx == 1) r[2] ^= 1;
            else if (fault.base_idx == 2) r[4] ^= 1;
            else r[6] ^= 1;
        }
        const u64 pm = p % FQ_M61;
        FQ_UNROLL
        for (int j = 0; j < 4; ++j)
            if ((MASK >> j) & 1) acc[j] = fq_add61(acc[j], fq_mulmod61(fq_mod61_2(r[2 * j], r[2 * j + 1]), pm));
        unsigned h = fq_hits<MASK>(p, r);
        if (fault.kind == 1 && p == fault.p) h ^= 1u << fault.k;
        if (fault.kind == 4) h &= ~(1u << fault.k);
        h &= fq_kmask_of(MASK);
        if (h) {
            const u32 slot = atomicAdd(hitcnt, 1u);
            if (slot < hitcap) { hitbuf[2 * slot] = p; hitbuf[2 * slot + 1] = h; }
        }
        // rows block (PLAN_ROWS_V2 4.2, 4.3): on the residues after the frozen fault hook
        fq_rows_prime<MASK>(p, r, table, filter_mode, sel, rf, rec, reccnt, reccap, rbad, rbad_p, rx);
    }
    for (int j = 0; j < 4; ++j) {
        red[tid] = acc[j];
        __syncthreads();
        for (u32 h = T >> 1; h > 0; h >>= 1) {
            if (tid < h) red[tid] = fq_add61(red[tid], red[tid + h]);
            __syncthreads();
        }
        if (tid == 0) rs_part[4 * (u64)blockIdx.x + j] = red[0];
        __syncthreads();
    }
    red[tid] = rx;   // primes of this block that took the exact path (plain sum, < 2^64)
    __syncthreads();
    for (u32 h = T >> 1; h > 0; h >>= 1) {
        if (tid < h) red[tid] += red[tid + h];
        __syncthreads();
    }
    if (tid == 0) rx_part[blockIdx.x] = red[0];
    __syncthreads();
}

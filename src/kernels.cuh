// kernels.cuh - device kernels of fqgpu (2026-12-10): segmented odd-only sieve (shared-memory segments for the small
// and medium base primes, a global-memory pass for the large ones), compaction to a sorted prime list, and the power
// kernel (the chains of dev_arith.cuh, checksums, hit test). DESIGN.md sections 2 and 3.
//
// Numbering: a batch covers the odd numbers lo + 2j, 0 <= j < nvalid (lo odd, lo >= 11). Bit j of the batch bitmap
// (word j >> 5, bit j & 31) is 1 iff lo + 2j is prime after the sieve. Chunks of C odd numbers, segments of S odd
// numbers (S divides C, 32 divides S). Base primes q (odd, ascending, q <= isqrt(top)) cross from max(q^2, first odd
// multiple), so a base prime itself is never crossed.
// Only __syncthreads, atomicAnd, atomicAdd and shared memory are used (no warp intrinsics), so the emulator is exact.
// Verification discipline: exact integer arithmetic; prime counts and residues gated against fqfamily and Python.
#pragma once
#include "dev_arith.cuh"

#define FQ_TPB_MAX 1024
#define FQ_MAXSMALL 1024
#define FQ_PAT_PERIOD 15015u   // 3 * 5 * 7 * 11 * 13, in odd numbers
#define FQ_PAT_WORDS 471       // ceil((15015 + 64) / 32) + 1

struct FqFault {
    int kind;          // 0 none, 1 miss (toggle the k test at p), 2 residue (flip bit 0 of base b's residue at p),
                       // 3 dropseg (sieve segment containing p written as zeros), 4 dropk (k never reported)
    unsigned k;        // 2..10
    unsigned base_idx; // 0..3 for the bases 2, 3, 5, 7
    u64 p;
};

// Offset j >= 0 of the first odd multiple m of q with m >= max(L, q^2), relative to the odd number L: m = L + 2j.
HD u64 fq_first_offset(u64 L, u64 q) {
    u64 r = L % q;
    u64 m = r ? L + (q - r) : L;
    if (!(m & 1)) m += q;
    u64 qq = q * q;
    if (m < qq) m = qq;
    return (m - L) >> 1;
}

// 32 pattern bits starting at bit position o (o < 15015) of the replicated pattern.
HD u32 fq_pattern_bits(const u32* pat, u32 o) {
    u32 w = o >> 5, s = o & 31;
    u32 lo = pat[w], hi = pat[w + 1];
    return s ? (lo >> s) | (hi << (32 - s)) : lo;
}

// Segments of S = 32 * swords odd numbers, grid-stride. Base primes base[kfirst .. nsmall) by the whole block,
// base[nsmall .. nmed) one thread per prime. Pattern (if pat != nullptr) replaces 3, 5, 7, 11, 13 (kfirst skips them).
__global__ void k_sieve_seg(u32* bits, u64 lo, u64 nvalid, u32 swords, const u32* base, u32 kfirst, u32 nsmall,
                            u32 nmed, const u32* pat, FqFault fault) {
    DYN_SHARED(u32, sw);
    __shared__ u32 soff[FQ_MAXSMALL];
    const u32 tid = threadIdx.x, T = blockDim.x;
    const u64 S = (u64)swords * 32;
    const u64 nseg = (nvalid + S - 1) / S;
    for (u64 s = blockIdx.x; s < nseg; s += gridDim.x) {
        const u64 L = lo + 2 * S * s;   // number of bit 0 of the segment
        if (pat) {
            const u32 base_o = (u32)(((L - 1) / 2) % FQ_PAT_PERIOD);
            for (u32 w = tid; w < swords; w += T) sw[w] = fq_pattern_bits(pat, (base_o + 32 * w) % FQ_PAT_PERIOD);
        } else {
            for (u32 w = tid; w < swords; w += T) sw[w] = 0xffffffffu;
        }
        for (u32 k = kfirst + tid; k < nsmall; k += T) {
            u64 j = fq_first_offset(L, base[k]);
            soff[k - kfirst] = (u32)(j < S ? j : S);
        }
        __syncthreads();
        for (u32 k = kfirst; k < nsmall; ++k) {
            const u64 q = base[k];
            for (u64 j = soff[k - kfirst] + (u64)tid * q; j < S; j += (u64)T * q)
                atomicAnd(&sw[j >> 5], ~(1u << (j & 31)));
        }
        for (u32 k = nsmall + tid; k < nmed; k += T) {
            const u64 q = base[k];
            for (u64 j = fq_first_offset(L, q); j < S; j += q) atomicAnd(&sw[j >> 5], ~(1u << (j & 31)));
        }
        __syncthreads();
        const u64 off0 = S * s;   // batch offset of bit 0
        const bool drop = fault.kind == 3 && fault.p >= L && fault.p < L + 2 * S;
        for (u32 w = tid; w < swords; w += T) {
            u32 x = sw[w];
            if (pat) {   // the pattern removed the primes 11 and 13 themselves
                for (u64 q = 11; q <= 13; q += 2)
                    if (q >= L && q < L + 2 * S && ((q - L) >> 1) >> 5 == w) x |= 1u << (((q - L) >> 1) & 31);
            }
            const u64 jw = off0 + 32 * (u64)w;
            if (jw >= nvalid) x = 0;
            else if (nvalid - jw < 32) x &= (1u << (nvalid - jw)) - 1;
            if (drop) x = 0;
            if (jw < nvalid) bits[jw >> 5] = x;
        }
        __syncthreads();
    }
}

// Large base primes base[klo .. khi): grid-stride over (chunk, prime) pairs, crossing in the global bitmap.
__global__ void k_sieve_large(u32* bits, u64 lo, u64 nvalid, u64 C, u32 nchunks, const u32* base, u32 klo, u32 khi) {
    const u64 nl = khi - klo;
    const u64 total = nl * nchunks;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (u64)gridDim.x * blockDim.x) {
        const u64 c = i / nl, q = base[klo + (i - c * nl)];
        const u64 off0 = c * C;
        const u64 lim = (nvalid - off0 < C) ? nvalid - off0 : C;
        const u64 L = lo + 2 * off0;
        for (u64 j = fq_first_offset(L, q); j < lim; j += q) {
            const u64 g = off0 + j;
            atomicAnd(&bits[g >> 5], ~(1u << (g & 31)));
        }
    }
}

// Block sum of v over the T threads (T power of two). Leaves the sum in red[0]. All threads must call it.
__device__ __forceinline__ void fq_block_sum_u32(u32* red, u32 v) {
    const u32 tid = threadIdx.x, T = blockDim.x;
    red[tid] = v;
    __syncthreads();
    for (u32 h = T >> 1; h > 0; h >>= 1) {
        if (tid < h) red[tid] += red[tid + h];
        __syncthreads();
    }
}

// Tiles of T words: tilecnt[t] = number of set bits.
__global__ void k_count(const u32* bits, u64 nwords, u64 ntiles, u32* tilecnt) {
    __shared__ u32 red[FQ_TPB_MAX];
    const u32 tid = threadIdx.x, T = blockDim.x;
    for (u64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const u64 w = t * T + tid;
        fq_block_sum_u32(red, w < nwords ? (u32)__popc(bits[w]) : 0u);
        if (tid == 0) tilecnt[t] = red[0];
        __syncthreads();
    }
}

// Tiles of T words: the primes of each word written at tileoff[t] + (exclusive prefix within the tile).
__global__ void k_scatter(const u32* bits, u64 nwords, u64 ntiles, const u64* tileoff, u64 lo, u64* primes) {
    __shared__ u32 sa[FQ_TPB_MAX], sb[FQ_TPB_MAX];
    const u32 tid = threadIdx.x, T = blockDim.x;
    for (u64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const u64 w = t * T + tid;
        const u32 x = w < nwords ? bits[w] : 0u;
        const u32 c = (u32)__popc(x);
        sa[tid] = c;
        __syncthreads();
        u32* src = sa;
        u32* dst = sb;
        for (u32 d = 1; d < T; d <<= 1) {   // Hillis-Steele inclusive scan, double buffered
            dst[tid] = src[tid] + (tid >= d ? src[tid - d] : 0u);
            __syncthreads();
            u32* tmp = src; src = dst; dst = tmp;
        }
        u64 pos = tileoff[t] + src[tid] - c;
        u32 y = x;
        while (y) {
            const int b = __ffs((int)y) - 1;
            primes[pos++] = lo + 2 * (32 * w + (u64)b);
            y &= y - 1;
        }
        __syncthreads();
    }
}

// Power kernel: for every prime p of the list (11 <= p < 2^60), the residues of the bases in MASK, the checksums
// (block partials in rs_part[4 blockIdx + j]), the hit test (hits appended to hitbuf as (p, mask) pairs). DUMP writes
// the residues (8 words per prime) to dump.
template <int MASK, bool DUMP>
__global__ void k_power(const u64* primes, u64 n, u64* rs_part, u64* hitbuf, u32* hitcnt, u32 hitcap, u64* dump,
                        FqFault fault) {
    __shared__ u64 red[FQ_TPB_MAX];
    const u32 tid = threadIdx.x, T = blockDim.x;
    u64 acc[4] = {0, 0, 0, 0};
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
        if (DUMP) {
            FQ_UNROLL
            for (int j = 0; j < 8; ++j) dump[8 * i + j] = r[j];
        }
        unsigned h = fq_hits<MASK>(p, r);
        if (fault.kind == 1 && p == fault.p) h ^= 1u << fault.k;
        if (fault.kind == 4) h &= ~(1u << fault.k);
        h &= fq_kmask_of(MASK);
        if (h) {
            const u32 slot = atomicAdd(hitcnt, 1u);
            if (slot < hitcap) { hitbuf[2 * slot] = p; hitbuf[2 * slot + 1] = h; }
        }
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
}

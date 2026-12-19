// dev_arith.cuh - host + device arithmetic of fqgpu (2026-12-10): residues b^p mod p^2 for the bases b = 2, 3, 5, 7
// by 128-bit Montgomery on 64-bit limbs (R = 2^128, m = p^2 < 2^120, p < 2^60), the hit test for k = 2..10 and the
// M61 checksums. Ported from fqfamily (public_a355959/src/fq_family.hpp, the lean chains l1) to explicit 64-bit
// limbs with __umul64hi (fq_umulhi), so that the same code runs on a GPU and in the emulator. No unsigned __int128 on the device.
//
// Lemmas used (proved in README, Method): for p >= 11 and b <= 7 < p, r_b = b^p mod p^2 = b + p t_b with t_b in
// [0, p); k^p == k + p (mod p^2) iff t_k == 1 (mod p); t_ab == a t_b + b t_a (mod p). Lean chains: for x < 14m,
// REDC(x^2) < 2m because 196 m < 2^128 (m < 2^120), so x <- y or x <- c y (c <= 7) stays < 14m without any
// conditional subtraction, and x^2 + U m < 2^256 keeps four limbs exact.
// Verification discipline: exact integer arithmetic only; gated against Python pow and fqfamily (gate E1).
#pragma once
#include "emu.hpp"

#define HD __host__ __device__ __forceinline__

static constexpr u64 FQ_M61 = ((u64)1 << 61) - 1;
static constexpr u64 FQ_DEV_PMAX = (u64)1 << 60;   // device chains need p < 2^60

// Bases mask: bit 0 = 2, bit 1 = 3, bit 2 = 5, bit 3 = 7. Bases needed by k (bit k of a hit mask).
HD unsigned fq_k_bases(unsigned k) {
    switch (k) {
    case 2: case 4: case 8: return 1;
    case 3: case 9: return 2;
    case 5: return 4;
    case 6: return 3;
    case 7: return 8;
    case 10: return 5;
    }
    return 0;
}
// Mask of the k (bits 2..10) that a bases mask can decide.
HD unsigned fq_kmask_of(unsigned bases) {
    unsigned m = 0;
    for (unsigned k = 2; k <= 10; ++k)
        if ((fq_k_bases(k) & bases) == fq_k_bases(k)) m |= 1u << k;
    return m;
}

HD u64 fq_umulhi(u64 a, u64 b) {   // high 64 bits of a b
#ifdef __CUDA_ARCH__
    return __umul64hi(a, b);
#else
    return (u64)(((unsigned __int128)a * b) >> 64);
#endif
}
HD int fq_bitlen64(u64 x) {
#ifdef __CUDA_ARCH__
    return x ? 64 - __clzll((long long)x) : 0;
#else
    return x ? 64 - __builtin_clzll(x) : 0;
#endif
}

// x^-1 mod 2^64 for odd x (Newton: 3, 6, 12, 24, 48, 96 correct bits).
HD u64 fq_inv64(u64 x) {
    u64 y = x;
    for (int i = 0; i < 5; ++i) y *= 2 - x * y;
    return y;
}

// ------------------------------------------------------------------------------------------------- M61 checksums
HD u64 fq_mod61_2(u64 lo, u64 hi) {   // (hi 2^64 + lo) mod M61 for hi < 2^58 (values < 2^122)
    u64 s = (lo & FQ_M61) + (lo >> 61) + (hi << 3);   // 2^64 == 2^3 (mod M61), hi << 3 < 2^61
    s = (s & FQ_M61) + (s >> 61);
    return s >= FQ_M61 ? s - FQ_M61 : s;
}
HD u64 fq_mulmod61(u64 a, u64 b) {    // a, b < M61
    u64 lo = a * b, hi = fq_umulhi(a, b);   // product < 2^122
    return fq_mod61_2(lo, hi);
}
HD u64 fq_add61(u64 a, u64 b) {
    u64 s = a + b;
    return s >= FQ_M61 ? s - FQ_M61 : s;
}

// ------------------------------------------------------------------------------------------------- Montgomery
struct FqMod {
    u64 m0, m1;    // m = p^2 = m1 2^64 + m0, m1 < 2^56
    u64 minv;      // -m^-1 mod 2^64
};

HD FqMod fq_mod_setup(u64 p) {
    FqMod M;
    M.m0 = p * p;
    M.m1 = fq_umulhi(p, p);
    M.minv = (u64)0 - fq_inv64(M.m0);
    return M;
}

// Two REDC rounds on t0..t3 (T < 2^256 - U m), result (t3, t2) = T 2^-128 mod m, < 2m for T < 4 m^2 + 2^128 m.
HD void fq_redc(u64 t0, u64 t1, u64 t2, u64 t3, const FqMod& M, u64& r0, u64& r1) {
    u64 u = t0 * M.minv;
    u64 h = fq_umulhi(u, M.m0) + (t0 != 0);   // t0 + lo(u m0) == 0 mod 2^64, carry iff t0 != 0
    u64 k;
    t1 += h; k = t1 < h; t2 += k; k = t2 < k; t3 += k;
    u64 l = u * M.m1, hh = fq_umulhi(u, M.m1);
    t1 += l; k = t1 < l;
    t2 += hh; u64 k2 = t2 < hh; t2 += k; k2 += t2 < k; t3 += k2;
    u = t1 * M.minv;
    h = fq_umulhi(u, M.m0) + (t1 != 0);
    t2 += h; k = t2 < h; t3 += k;
    l = u * M.m1; hh = fq_umulhi(u, M.m1);
    t2 += l; k = t2 < l; t3 += hh + k;
    r0 = t2; r1 = t3;
}

// REDC(x^2) for x < 14m < 2^124 (so x1 < 2^60), result < 2m.
HD void fq_msqr(u64 x0, u64 x1, const FqMod& M, u64& r0, u64& r1) {
    u64 a0 = x0 * x0, a1 = fq_umulhi(x0, x0);
    u64 b0 = x0 * x1, b1 = fq_umulhi(x0, x1);       // x0 x1 < 2^124
    u64 c0 = x1 * x1, c1 = fq_umulhi(x1, x1);       // < 2^120
    u64 d0 = b0 << 1, d1 = (b1 << 1) | (b0 >> 63);  // 2 x0 x1 < 2^125: two limbs
    u64 t1 = a1 + d0, k = t1 < d0;
    u64 t2 = c0 + d1, k2 = t2 < d1;
    t2 += k; k2 += t2 < k;
    u64 t3 = c1 + k2;
    fq_redc(a0, t1, t2, t3, M, r0, r1);
}

// Out of Montgomery form, canonical: REDC(x, 0) <= m for x < 2^128, then one subtraction.
HD void fq_mout(u64 x0, u64 x1, const FqMod& M, u64& r0, u64& r1) {
    fq_redc(x0, x1, 0, 0, M, r0, r1);
    if (r1 > M.m1 || (r1 == M.m1 && r0 >= M.m0)) {
        u64 br = r0 < M.m0;
        r0 -= M.m0;
        r1 -= M.m1 + br;
    }
}

// R mod m = 2^128 mod m without a 128-bit division: v = 2^(L-1) < m (m odd, L = bitlen m), 129 - L doublings.
HD void fq_rmod(const FqMod& M, u64& v0, u64& v1) {
    int L = M.m1 ? 64 + fq_bitlen64(M.m1) : fq_bitlen64(M.m0);
    if (L - 1 >= 64) { v1 = (u64)1 << (L - 1 - 64); v0 = 0; }
    else { v1 = 0; v0 = (u64)1 << (L - 1); }
    for (int i = L - 1; i < 128; ++i) {   // v < m < 2^120: 2v fits
        v1 = (v1 << 1) | (v0 >> 63);
        v0 <<= 1;
        if (v1 > M.m1 || (v1 == M.m1 && v0 >= M.m0)) {
            u64 br = v0 < M.m0;
            v0 -= M.m0;
            v1 -= M.m1 + br;
        }
    }
}

// c v for a small c (v < 2^121, c <= 7).
HD void fq_mul_small(u64 v0, u64 v1, u64 c, u64& r0, u64& r1) {
    r0 = v0 * c;
    r1 = v1 * c + fq_umulhi(v0, c);
}

// One lean step for base c in {3, 5, 7}: y = REDC(x^2), x <- y + ((c-1) y AND mask).
template <int C>
HD void fq_step_c(u64& x0, u64& x1, const FqMod& M, u64 mask) {
    u64 y0, y1;
    fq_msqr(x0, x1, M, y0, y1);
    u64 d0, d1;
    if (C == 3) { d0 = y0 << 1; d1 = (y1 << 1) | (y0 >> 63); }
    else if (C == 5) { d0 = y0 << 2; d1 = (y1 << 2) | (y0 >> 62); }
    else {   // 6y = 4y + 2y
        u64 e0 = y0 << 2, e1 = (y1 << 2) | (y0 >> 62);
        u64 f0 = y0 << 1, f1 = (y1 << 1) | (y0 >> 63);
        d0 = e0 + f0;
        d1 = e1 + f1 + (d0 < e0);
    }
    d0 &= mask; d1 &= mask;
    x0 = y0 + d0;
    x1 = y1 + d1 + (x0 < d0);
}

// Residues r[2j], r[2j+1] (low, high limb) of b_j^p mod p^2 for the bases b_j = 2, 3, 5, 7 that are on in MASK.
// Requires 11 <= p < 2^60. Off bases are left untouched.
template <int MASK>
HD void fq_family_residues(u64 p, u64* r) {
    const FqMod M = fq_mod_setup(p);
    u64 o0, o1;
    fq_rmod(M, o0, o1);
    u64 x20 = 0, x21 = 0, x30 = 0, x31 = 0, x50 = 0, x51 = 0, x70 = 0, x71 = 0;
    if (MASK & 1) fq_mul_small(o0, o1, 2, x20, x21);
    if (MASK & 2) fq_mul_small(o0, o1, 3, x30, x31);
    if (MASK & 4) fq_mul_small(o0, o1, 5, x50, x51);
    if (MASK & 8) fq_mul_small(o0, o1, 7, x70, x71);
    for (int i = fq_bitlen64(p) - 2; i >= 0; --i) {
        const u64 bit = (p >> i) & 1;
        const u64 mask = (u64)0 - bit;
        if (MASK & 1) {
            u64 y0, y1;
            fq_msqr(x20, x21, M, y0, y1);
            x21 = (y1 << bit) | ((y0 >> 63) & bit);
            x20 = y0 << bit;
        }
        if (MASK & 2) fq_step_c<3>(x30, x31, M, mask);
        if (MASK & 4) fq_step_c<5>(x50, x51, M, mask);
        if (MASK & 8) fq_step_c<7>(x70, x71, M, mask);
    }
    if (MASK & 1) fq_mout(x20, x21, M, r[0], r[1]);
    if (MASK & 2) fq_mout(x30, x31, M, r[2], r[3]);
    if (MASK & 4) fq_mout(x50, x51, M, r[4], r[5]);
    if (MASK & 8) fq_mout(x70, x71, M, r[6], r[7]);
}

// L < 15p, p < 2^60: L == 1 (mod p) iff (L + p - 1) p^-1 mod 2^64 < 16.
HD bool fq_one_mod_p(u64 L, u64 p, u64 pinv) { return (L + p - 1) * pinv < 16; }

// Hit mask (bit k set iff k^p == k + p mod p^2) for 11 <= p < 2^60 from canonical residues r (as above), only for the
// k decidable from MASK.
template <int MASK>
HD unsigned fq_hits(u64 p, const u64* r) {
    const u64 pinv = fq_inv64(p);
    u64 t2 = 0, t3 = 0, t5 = 0, t7 = 0;
    if (MASK & 1) t2 = (r[0] - 2) * pinv;   // low 64 bits of r - 2 = p t2 exactly, t2 < p
    if (MASK & 2) t3 = (r[2] - 3) * pinv;
    if (MASK & 4) t5 = (r[4] - 5) * pinv;
    if (MASK & 8) t7 = (r[6] - 7) * pinv;
    unsigned h = 0;
    if (MASK & 1) {
        if (t2 == 1) h |= 1u << 2;
        if (fq_one_mod_p(t2 * 4, p, pinv)) h |= 1u << 4;
        if (fq_one_mod_p(t2 * 12, p, pinv)) h |= 1u << 8;
    }
    if (MASK & 2) {
        if (t3 == 1) h |= 1u << 3;
        if (fq_one_mod_p(t3 * 6, p, pinv)) h |= 1u << 9;
    }
    if ((MASK & 3) == 3 && fq_one_mod_p(t3 * 2 + t2 * 3, p, pinv)) h |= 1u << 6;
    if ((MASK & 4) && t5 == 1) h |= 1u << 5;
    if ((MASK & 5) == 5 && fq_one_mod_p(t5 * 2 + t2 * 5, p, pinv)) h |= 1u << 10;
    if ((MASK & 8) && t7 == 1) h |= 1u << 7;
    return h;
}

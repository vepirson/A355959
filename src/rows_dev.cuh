// rows_dev.cuh - device mathematics of the rows add-on of fqgpu (PLAN_ROWS_V2, 2026-12-12): from the residues
// r_b = b^p mod p^2 (b = 2, 3, 5, 7) of the frozen chains to the Fermat quotients q_b (M3, per-base inverse tables),
// the residue guard (4.2 step 2), the reciprocal route F0 to c_h = floor((2^63 - 1) / p_h) (4.4), the fixed-point
// fractions and thresholds of the filter (F1, F2, F3), the exact loop over the row table with the selection and the
// recording rule R5f (4.3), the positive-control faults (5.3), and the test kernels of gates R0 / R0b.
//
// Lemmas (PLAN_ROWS_V2 section 2): q_b == b^-1 t_b (mod p) with t_b = (r_b - b) / p; x_b = t_b + j_b p with
// j_b == -t_b p^-1 (mod b) is divisible by b and x_b / b = q_b exactly (M3). Every entry value is
// v_e == sum_i d_e,i q_i (mod p) (M4). The filter never misses (F3) and the three filter modes record the same set
// (F4). The exact path reduces term by term (mulsmall), every intermediate is below 2p < 2^61.
// Verification discipline: exact integer arithmetic (the floats of F0 only choose a starting point, integer loops
// decide), gated by R0 (edge primes, adversarial quotients, the filter contract, the true residues against the
// definition on the host) and R0b (F0 against the division for every p_h) on the emulator and the card.
#pragma once
#include "dev_arith.cuh"
#include "rows_table.h"
#include "rows_filter.cuh"

#define DEV __device__ __forceinline__

static constexpr u64 FQ_ROWS_FILTER_MIN = (u64)1 << 32;   // the filter runs for p > 2^32, below every prime is exact

struct FqSel {               // effective selection rsel as entry bits, and the families that hold a selected entry
    u32 w[FQ_SELW];
    u32 fam_on;
};

// Positive controls (PLAN_ROWS_V2 5.3). recdrop acts on the host only.
enum { FQ_RF_NONE = 0, FQ_RF_ROWVAL = 1, FQ_RF_ROWMISS = 2, FQ_RF_RECDROP = 3, FQ_RF_ROWMARGIN = 4, FQ_RF_SELLEAK = 5 };
struct FqRowFault {
    int kind;
    u32 entry;   // entry id (rowval, rowmiss, selleak)
    int cls;     // filter class whose margin is 0 (rowmargin), else -1
    u64 p;
};

// Everything the filter needs per prime (p > 2^32).
struct FqRowsPrep {
    int k;            // bitlen(p) - 32, in [1, 28]
    u32 ph;           // p >> k, in [2^31, 2^32)
    u64 ch;           // floor((2^63 - 1) / ph)
    u32 f[4];         // fractions f_b ~ q_b 2^32 / p (0 for bases that are off)
    u32 W[2];         // W_L for L = 1000 and L = 65536 (F2)
    u32 T[FQ_NCLS];   // class thresholds W_(L_c) + margin_c
    u32 T2[FQ_NCLS];  // 2 T
};

// ------------------------------------------------------------------------------------------------ M3: q_b from r_b
// Per-base inverse tables ip_b[p mod b] (review T1), packed as nibbles: ip_3 = [-, 1, 2], ip_5 = [-, 1, 3, 2, 4],
// ip_7 = [-, 1, 4, 5, 2, 3, 6].
#define FQ_IP3 0x210u
#define FQ_IP5 0x42310u
#define FQ_IP7 0x6325410u
template <int B>
HD u64 fq_rows_q_odd(u64 t, u64 p) {   // q_b for b = 3, 5, 7 from t_b < p
    const u32 pack = B == 3 ? FQ_IP3 : B == 5 ? FQ_IP5 : FQ_IP7;
    const u64 binv = B == 3 ? 0xAAAAAAAAAAAAAAABull : B == 5 ? 0xCCCCCCCCCCCCCCCDull : 0x6DB6DB6DB6DB6DB7ull;
    const u32 tm = (u32)(t % (u64)B), pm = (u32)(p % (u64)B);
    const u32 ip = (pack >> (4 * pm)) & 15u;
    const u32 j = ((B - tm) % B) * ip % B;
    const u64 x = t + (u64)j * p;   // < 7 p < 2^63, divisible by B
    return x * binv;                 // x / B exactly
}

// t_b for b in MASK (low limbs r[2i]), the residue guard (false iff some t_b >= p: the residue is not canonical) and
// q_b by M3. q_b = 0 for the bases that are off.
template <int MASK>
HD bool fq_rows_quotients(u64 p, const u64* r, u64* q, u64* t_out = nullptr) {
    const u64 pinv = fq_inv64(p);
    u64 t2 = 0, t3 = 0, t5 = 0, t7 = 0;
    if (MASK & 1) t2 = (r[0] - 2) * pinv;
    if (MASK & 2) t3 = (r[2] - 3) * pinv;
    if (MASK & 4) t5 = (r[4] - 5) * pinv;
    if (MASK & 8) t7 = (r[6] - 7) * pinv;
    if (t_out) { t_out[0] = t2; t_out[1] = t3; t_out[2] = t5; t_out[3] = t7; }
    const bool ok = t2 < p && t3 < p && t5 < p && t7 < p;   // off bases have t = 0 < p
    q[0] = q[1] = q[2] = q[3] = 0;
    if (!ok) return false;
    if (MASK & 1) q[0] = (t2 + (t2 & 1) * p) >> 1;
    if (MASK & 2) q[1] = fq_rows_q_odd<3>(t3, p);
    if (MASK & 4) q[2] = fq_rows_q_odd<5>(t5, p);
    if (MASK & 8) q[3] = fq_rows_q_odd<7>(t7, p);
    return true;
}

// ------------------------------------------------------------------------------------------------ F0: c_h
// c_h = floor((2^63 - 1) / ph) for ph in [2^31, 2^32) by a float32 reciprocal, one float32 correction and exact
// integer steps (PLAN_ROWS_V2 4.4 F0). The roundings are IEEE (device intrinsics, host SSE floats), so the emulator
// reproduces the device bit for bit. *steps (if given) = number of integer correction steps.
HD u64 fq_rows_ch_rcp(u32 ph, u32* steps = nullptr) {
    const u64 N = 0x7fffffffffffffffull;
#ifdef __CUDA_ARCH__
    const float x = __uint2float_rn(ph);
    const float r = __frcp_rn(x);
    u64 c = __float2ull_rz(__fmul_rn(r, 9223372036854775808.0f));
    const long long e = (long long)(N - c * (u64)ph);
    c += (u64)__float2ll_rz(__fmul_rn(__ll2float_rn(e), r));
#else
    const float x = (float)ph;
    const float r = 1.0f / x;
    u64 c = (u64)(r * 9223372036854775808.0f);
    const long long e = (long long)(N - c * (u64)ph);
    c += (u64)(long long)((float)e * r);
#endif
    long long rem = (long long)(N - c * (u64)ph);
    u32 st = 0;
    while (rem < 0) { c -= 1; rem += (long long)ph; ++st; }
    while (rem >= (long long)ph) { c += 1; rem -= (long long)ph; ++st; }
    if (steps) *steps = st;
    return c;
}
// The reference (64-bit division), used by the test kernels only.
HD u64 fq_rows_ch_div(u32 ph) { return 0x7fffffffffffffffull / (u64)ph; }

// ------------------------------------------------------------------------------------------------ F1, F2: the filter set-up
// For p > 2^32 and canonical q (q_b < p): k, ph, c_h, the fractions f_b and the thresholds. nomargin_cls >= 0 sets the
// margin of that class to 0 (fault rowmargin), -1 otherwise.
HD void fq_rows_prep(u64 p, const u64* q, int nomargin_cls, FqRowsPrep& P) {
    P.k = fq_bitlen64(p) - 32;
    P.ph = (u32)(p >> P.k);
    P.ch = fq_rows_ch_rcp(P.ph);
    for (int i = 0; i < 4; ++i) P.f[i] = (u32)(((q[i] >> P.k) * P.ch) >> 31);
    P.W[0] = (u32)(((u64)FQ_CLS_L_0 * (P.ch + 1)) >> (31 + P.k)) + 1u;
    P.W[1] = (u32)(((u64)FQ_CLS_L_1 * (P.ch + 1)) >> (31 + P.k)) + 1u;
    const u32 margin[FQ_NCLS] = {FQ_CLS_MARGIN_0, FQ_CLS_MARGIN_1, FQ_CLS_MARGIN_2, FQ_CLS_MARGIN_3};
    const u32 wl[FQ_NCLS] = {P.W[FQ_CLS_L_0 == 65536u], P.W[FQ_CLS_L_1 == 65536u], P.W[FQ_CLS_L_2 == 65536u],
                             P.W[FQ_CLS_L_3 == 65536u]};
    for (int c = 0; c < FQ_NCLS; ++c) {
        P.T[c] = wl[c] + (c == nomargin_cls ? 0u : margin[c]);
        P.T2[c] = 2u * P.T[c];
    }
}

// ------------------------------------------------------------------------------------------------ exact arithmetic
HD u64 fq_addmod(u64 a, u64 b, u64 p) { const u64 s = a + b; return s >= p ? s - p : s; }
HD u64 fq_submod(u64 a, u64 b, u64 p) { return a >= b ? a - b : a + p - b; }
HD u64 fq_mulsmall(u64 x, u32 u, u64 p) {   // u x mod p for x < p, 1 <= u < 2^9
    u64 r = 0;
    for (int i = 8; i >= 0; --i) {
        r = fq_addmod(r, r, p);
        if ((u >> i) & 1u) r = fq_addmod(r, x, p);
    }
    return r;
}
HD long long fq_sym(u64 v, u64 p) { return v <= (p - 1) / 2 ? (long long)v : (long long)v - (long long)p; }

// One entry at one prime: the loop filter verdict (only when filt), the exact value v = v_e(p) mod p, its symmetric
// residue s and the decision of rule R5f.
struct FqEntryEval {
    bool loop_pass;
    u64 v;
    long long s;
    bool rec;
};
HD bool fq_rows_loop_filter(const FqRow& R, const FqRowsPrep& P, int nomargin_cls) {
    u32 phi = 0;
    for (int i = 0; i < 4; ++i) phi += (u32)R.d[i] * P.f[i];   // wraps mod 2^32, any order (ring identity)
    const u32 T = P.W[R.L == 65536u] + ((int)R.cls == nomargin_cls ? 0u : R.margin);
    return (u32)(phi + T) <= 2u * T;
}
HD u64 fq_rows_value(const FqRow& R, u64 p, const u64* q) {
    u64 v = 0;
    for (int i = 0; i < 4; ++i) {
        const int d = R.d[i];
        if (d == 0) continue;
        const u64 w = fq_mulsmall(q[i], (u32)(d > 0 ? d : -d), p);
        v = d > 0 ? fq_addmod(v, w, p) : fq_submod(v, w, p);
    }
    return v;
}
HD bool fq_rows_decide(const FqRow& R, u64 p, long long s) {   // rule R5f
    if (p > (u64)R.pfull) return (s < 0 ? -s : s) <= (long long)R.L;
    return s == (long long)R.ex0 || (R.nex == 2 && s == (long long)R.ex1);
}

// ------------------------------------------------------------------------------------------------ atomics
DEV void fq_atomic_min_u64(u64* a, u64 v) {
#ifdef __CUDA_ARCH__
    atomicMin((unsigned long long*)a, (unsigned long long)v);
#else
    u64 cur = __atomic_load_n(a, __ATOMIC_RELAXED);
    while (v < cur && !__atomic_compare_exchange_n(a, &cur, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
#endif
}

DEV void fq_rows_put(u64* rec, u32* reccnt, u32 reccap, u64 p, u32 e, long long s) {
    const u32 slot = atomicAdd(reccnt, 1u);
    if (slot < reccap) {
        rec[2 * (u64)slot] = p;
        rec[2 * (u64)slot + 1] = ((u64)e << 32) | (u64)(u32)(int)s;
    }
}

// ------------------------------------------------------------------------------------------------ 4.2 steps 4-7, 4.3
// From canonical quotients: filter (p > 2^32, modes 1 and 2), exact loop over the selected entries, records. Returns
// true iff the prime took the exact path (rx). mode 0: exact for every entry, 1: generated filter then loop filter,
// 2: loop filter only.
template <int MASK>
DEV bool fq_rows_from_q(u64 p, const u64* q, const FqRow* table, int mode, const FqSel& sel, const FqRowFault& rf,
                        u64* rec, u32* reccnt, u32 reccap) {
    const bool filt = p > FQ_ROWS_FILTER_MIN && mode != 0;
    const int nomargin = rf.kind == FQ_RF_ROWMARGIN ? rf.cls : -1;
    FqRowsPrep P = {};   // read only when filt (zero-initialised to keep the compiler quiet)
    bool any = true;
    if (filt) {
        fq_rows_prep(p, q, nomargin, P);
        if (mode == 1) any = fq_rows_filter_any<MASK>(P.f[0], P.f[1], P.f[2], P.f[3], P.T, P.T2, sel.fam_on);
    }
    if (any) {
        for (u32 e = 0; e < FQ_NROWS; ++e) {
            if (!((sel.w[e >> 5] >> (e & 31)) & 1u)) continue;
            const FqRow R = table[e];
            if ((R.supp & MASK) != R.supp) continue;
            if (filt && !fq_rows_loop_filter(R, P, nomargin)) continue;
            u64 v = fq_rows_value(R, p, q);
            if (rf.kind == FQ_RF_ROWVAL && p == rf.p && e == rf.entry) v = fq_addmod(v, 1, p);
            const long long s = fq_sym(v, p);
            if (fq_rows_decide(R, p, s) && !(rf.kind == FQ_RF_ROWMISS && p == rf.p && e == rf.entry))
                fq_rows_put(rec, reccnt, reccap, p, e, s);
        }
    }
    if (rf.kind == FQ_RF_SELLEAK && p == rf.p) {   // positive control of the host selection guard (R9 b1, b2)
        const FqRow R = table[rf.entry];
        fq_rows_put(rec, reccnt, reccap, p, rf.entry, fq_sym(fq_rows_value(R, p, q), p));
    }
    return any;
}

// The whole rows block of one prime (4.2): quotients with the residue guard, then fq_rows_from_q. rx += 1 when the
// prime took the exact path. A prime whose residues fail the guard is counted in rbad (smallest such p in rbad_p)
// and makes no record.
template <int MASK>
DEV void fq_rows_prime(u64 p, const u64* r, const FqRow* table, int mode, const FqSel& sel, const FqRowFault& rf,
                       u64* rec, u32* reccnt, u32 reccap, u32* rbad, u64* rbad_p, u64& rx) {
    u64 q[4];
    if (!fq_rows_quotients<MASK>(p, r, q)) {
        atomicAdd(rbad, 1u);
        fq_atomic_min_u64(rbad_p, p);
        return;
    }
    if (fq_rows_from_q<MASK>(p, q, table, mode, sel, rf, rec, reccnt, reccap)) rx += 1;
}

// Runtime dispatch of the generated filter over the 15 base masks (test kernels only).
HD void fq_rows_filter_bits_rt(int mask, const u32* f, const u32* T, const u32* T2, u32 fam_on, u32* bits) {
    switch (mask) {
#define FQ_FB(M) case M: fq_rows_filter_bits<M>(f[0], f[1], f[2], f[3], T, T2, fam_on, bits); break;
        FQ_FB(1) FQ_FB(2) FQ_FB(3) FQ_FB(4) FQ_FB(5) FQ_FB(6) FQ_FB(7) FQ_FB(8) FQ_FB(9) FQ_FB(10) FQ_FB(11)
        FQ_FB(12) FQ_FB(13) FQ_FB(14) FQ_FB(15)
#undef FQ_FB
    default: for (int w = 0; w < FQ_SELW; ++w) bits[w] = 0xffffffffu;   // never: makes the test fail loudly
    }
}
HD bool fq_rows_filter_any_rt(int mask, const u32* f, const u32* T, const u32* T2, u32 fam_on) {
    switch (mask) {
#define FQ_FA(M) case M: return fq_rows_filter_any<M>(f[0], f[1], f[2], f[3], T, T2, fam_on);
        FQ_FA(1) FQ_FA(2) FQ_FA(3) FQ_FA(4) FQ_FA(5) FQ_FA(6) FQ_FA(7) FQ_FA(8) FQ_FA(9) FQ_FA(10) FQ_FA(11)
        FQ_FA(12) FQ_FA(13) FQ_FA(14) FQ_FA(15)
#undef FQ_FA
    }
    return true;
}

// ================================================================================================ test kernels (R0, R0b)
// R0 part A: one case = (p > 2^32, quotients q, entry e). Output: the set-up, the generated filter bits under all 15
// masks (fam_on = all), the generated "any" under mask 15, the loop filter verdict of e, its exact value and decision.
struct FqRtCase {
    u64 p;
    u64 q[4];
    u32 e;
    u32 pad;
};
struct FqRtOut {
    u64 ch;
    u32 f[4];
    u32 T[FQ_NCLS];
    u32 W[2];
    u32 bits[15][FQ_SELW];
    u32 any15;
    u32 loop_pass;
    u64 v;
    long long s;
    u32 rec;
    u32 pad;
};
__global__ void k_rowtest(const FqRtCase* cs, u64 n, const FqRow* table, FqRtOut* out, int nomargin) {
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        const FqRtCase c = cs[i];
        FqRtOut o;
        FqRowsPrep P;
        fq_rows_prep(c.p, c.q, nomargin, P);   // nomargin >= 0 only in the red arm of R0 (--red-nomargin)
        o.ch = P.ch;
        for (int j = 0; j < 4; ++j) o.f[j] = P.f[j];
        for (int j = 0; j < FQ_NCLS; ++j) o.T[j] = P.T[j];
        o.W[0] = P.W[0]; o.W[1] = P.W[1];
        for (int m = 1; m <= 15; ++m) fq_rows_filter_bits_rt(m, P.f, P.T, P.T2, 15u, o.bits[m - 1]);
        o.any15 = fq_rows_filter_any<15>(P.f[0], P.f[1], P.f[2], P.f[3], P.T, P.T2, 15u) ? 1u : 0u;
        const FqRow R = table[c.e];
        o.loop_pass = fq_rows_loop_filter(R, P, nomargin) ? 1u : 0u;
        o.v = fq_rows_value(R, c.p, c.q);
        o.s = fq_sym(o.v, c.p);
        o.rec = (o.loop_pass && fq_rows_decide(R, c.p, o.s)) ? 1u : 0u;
        o.pad = 0;
        out[i] = o;
    }
}

// R0 part B: the contract of the generated functions on raw inputs (f, T, T2, mask, fam_on).
struct FqRtRaw {
    u32 f[4];
    u32 T[FQ_NCLS];
    u32 T2[FQ_NCLS];
    u32 mask, fam_on;
};
struct FqRtRawOut {
    u32 bits[FQ_SELW];
    u32 any;
};
__global__ void k_rowtest_contract(const FqRtRaw* cs, u64 n, FqRtRawOut* out) {
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        const FqRtRaw c = cs[i];
        FqRtRawOut o;
        fq_rows_filter_bits_rt((int)c.mask, c.f, c.T, c.T2, c.fam_on, o.bits);
        o.any = fq_rows_filter_any_rt((int)c.mask, c.f, c.T, c.T2, c.fam_on) ? 1u : 0u;
        out[i] = o;
    }
}

// R0 part C: true residues. For each prime: the frozen chains for MASK, the quotients (guard), every supported
// entry's exact symmetric value (vals[FQ_NROWS * i + e], 0 for unsupported entries), and the production path
// fq_rows_prime<MASK> in the given mode with the given selection into the record buffer. flip_p: the low limb of
// r_3 is flipped at that prime (the frozen residue fault), so the guard must fire there.
template <int MASK>
__global__ void k_rowtest_true(const u64* ps, u64 n, const FqRow* table, int mode, FqSel sel, FqRowFault rf, u64 flip_p,
                               long long* vals, u64* tvals, u64* rec, u32* reccnt, u32 reccap, u32* rbad, u64* rbad_p,
                               u64* rx_out) {
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        const u64 p = ps[i];
        u64 r[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        fq_family_residues<MASK>(p, r);
        if (p == flip_p) r[2] ^= 1;
        u64 q[4], t[4];
        const bool ok = fq_rows_quotients<MASK>(p, r, q, t);
        for (int j = 0; j < 4; ++j) tvals[4 * i + j] = t[j];
        for (u32 e = 0; e < FQ_NROWS; ++e) {
            const FqRow R = table[e];
            vals[FQ_NROWS * i + e] = (ok && (R.supp & MASK) == R.supp) ? fq_sym(fq_rows_value(R, p, q), p) : 0;
        }
        u64 rx = 0;
        fq_rows_prime<MASK>(p, r, table, mode, sel, rf, rec, reccnt, reccap, rbad, rbad_p, rx);
        rx_out[i] = rx;
    }
}

// R0 part D: random quotient vectors at primes above 2^32, in modes 0, 1 and 2 (F4: identical record sets), and the
// filter pass counts (false-positive rates). Records of mode m go to rec + 2 reccap m.
struct FqRtRand {
    u64 p;
    u64 q[4];
};
struct FqRtRandOut {
    u32 any;         // generated filter (class thresholds) passed
    u32 nloop;       // entries whose loop filter passed
    u32 e_first;     // first entry whose loop filter passed (FQ_NROWS if none)
    u32 pad;
};
__global__ void k_rowtest_modes(const FqRtRand* cs, u64 n, const FqRow* table, FqSel sel, int all_modes, u64* rec,
                                u32* reccnt, u32 reccap, FqRtRandOut* out) {
    const FqRowFault none = {FQ_RF_NONE, 0, -1, 0};
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        const FqRtRand c = cs[i];
        FqRowsPrep P;
        fq_rows_prep(c.p, c.q, -1, P);
        FqRtRandOut o;
        o.any = fq_rows_filter_any<15>(P.f[0], P.f[1], P.f[2], P.f[3], P.T, P.T2, sel.fam_on) ? 1u : 0u;
        o.nloop = 0;
        o.e_first = FQ_NROWS;
        for (u32 e = 0; e < FQ_NROWS; ++e)
            if (((sel.w[e >> 5] >> (e & 31)) & 1u) && fq_rows_loop_filter(table[e], P, -1)) {
                if (!o.nloop) o.e_first = e;
                o.nloop++;
            }
        if (all_modes) fq_rows_from_q<15>(c.p, c.q, table, 0, sel, none, rec, &reccnt[0], reccap);
        fq_rows_from_q<15>(c.p, c.q, table, 1, sel, none, rec + 2 * (u64)reccap, &reccnt[1], reccap);
        if (all_modes) fq_rows_from_q<15>(c.p, c.q, table, 2, sel, none, rec + 4 * (u64)reccap, &reccnt[2], reccap);
        o.pad = 0;
        out[i] = o;
    }
}

// R0b: F0 against the division for ph = 2^31 + i, i in [0, 2^31). Per thread: differences, the first differing ph,
// the largest number of integer steps. part[3 tid_global + j].
__global__ void k_rcptest(u64 nthreads_total, u64* part) {
    const u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 ndiff = 0, first = 0, maxst = 0;
    for (u64 i = g; i < ((u64)1 << 31); i += nthreads_total) {
        const u32 ph = (u32)(((u64)1 << 31) + i);
        u32 st = 0;
        const u64 a = fq_rows_ch_rcp(ph, &st);
        const u64 b = fq_rows_ch_div(ph);
        if (a != b) { if (!ndiff) first = ph; ++ndiff; }
        if (st > maxst) maxst = st;
    }
    part[3 * g] = ndiff;
    part[3 * g + 1] = first;
    part[3 * g + 2] = maxst;
}

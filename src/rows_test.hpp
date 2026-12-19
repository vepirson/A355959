// rows_test.hpp - the rowtest mode of fqgpu (gates R0 and R0b of the rows add-on, PLAN_ROWS_V2 section 8), host side.
// The device side is the test kernels of rows_dev.cuh, which call the same HD / device functions as the production
// kernel (fq_rows_quotients, fq_rows_prep, fq_rows_ch_rcp, the generated filter, fq_rows_loop_filter, fq_rows_value,
// fq_rows_decide, fq_rows_from_q, fq_rows_prime). The host re-derives everything it compares with on its own: c_h by
// the 64-bit division, the entry values by the definitions with unsigned __int128 powers mod p^2 (host_slow.hpp), the
// filter contract entry by entry from the table's coefficient vectors.
//
//   fqgpu rowtest [--threads N] [--seed S] [--per-prime N] [--edges] [--fp-samples N] [--contract-random N] < primes
//       R0: part A (with --edges) adversarial quotient vectors at every prime above 2^32 for every entry and the
//       values s in {-L, -L+1, -1, 0, 1, L-1, L, L+1, -L-1, random}, pools pushing the fixed-point error down and up;
//       part B the generated filter against its contract (random and placed inputs, 15 masks, 16 fam_on values);
//       part C the true residues of the primes below 2^32 and 50 primes above, all 15 masks, against the definition,
//       the production path in modes 0, 1, 2, the residue guard and the faults; part D random quotient vectors at
//       the primes above 2^32 (--per-prime per prime) in modes 0, 1, 2 and --fp-samples draws for the observed
//       false-positive rates. Summary lines only, one RESULT line, exit 0 on PASS and 1 on FAIL.
//   fqgpu rowtest --rcp-exhaustive [--threads N]
//       R0b: F0 against the division for all 2^31 values of p_h, the largest number of integer steps.
// Verification discipline: exact comparisons only, every device result checked against an independent host
// derivation, positive controls (guard, faults) must fire.
#pragma once
#include "rows_dev.cuh"
#include "host_slow.hpp"
#include <climits>
#include <cstdarg>
#include <tuple>

struct RtRng {   // splitmix64
    u64 s;
    u64 next() {
        u64 z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    u64 below(u64 n) { return n ? next() % n : 0; }
};

static u64 rt_mulmod(u64 a, u64 b, u64 p) { return (u64)((u128)a * b % p); }   // p < 2^63
static u64 rt_powmod(u64 a, u64 e, u64 p) {
    u64 r = 1 % p;
    a %= p;
    while (e) { if (e & 1) r = rt_mulmod(r, a, p); a = rt_mulmod(a, a, p); e >>= 1; }
    return r;
}
static u64 rt_mod_signed(long long x, u64 p) {   // x mod p in [0, p)
    long long r = x % (long long)p;
    return r < 0 ? (u64)(r + (long long)p) : (u64)r;
}
static u128 rt_powmod128(u128 b, u64 e, u128 m) {   // m < 2^120: fast path when m < 2^64
    if (m >> 64) return slow_powmod(b, e, m);
    u128 r = 1 % m;
    b %= m;
    while (e) { if (e & 1) r = r * b % m; b = b * b % m; e >>= 1; }
    return r;
}
static long long rt_sym(u64 v, u64 p) { return v <= (p - 1) / 2 ? (long long)v : (long long)v - (long long)p; }

// The value of an entry at p by its definition (PLAN_ROWS_V2 5.4 step 3), as the symmetric residue.
static long long host_entry_value(const FqRowDef& D, u64 p) {
    const u128 m = (u128)p * p;
    u128 x = 0;
    switch (D.type) {
    case 0: x = (rt_powmod128(D.a, p - 1, m) + m - 1) % m; break;
    case 1: x = (rt_powmod128(D.num, p - 1, m) + m - rt_powmod128(D.den, p - 1, m)) % m; break;
    case 3: x = (rt_powmod128(D.a, p, m) + m - (u128)D.a % m) % m; break;
    default:
        for (int j = 1; j <= 10; ++j) {
            int c = D.lambda[j];
            if (!c) continue;
            const u128 t = (rt_powmod128((u128)j, p, m) + m - (u128)j) % m;
            for (; c > 0; --c) x = (x + t) % m;
            for (; c < 0; ++c) x = (x + m - t) % m;
        }
    }
    if (x % p) { fprintf(stderr, "rowtest: internal: value of a definition not divisible by p at p=%" PRIu64 "\n", p); exit(5); }
    return rt_sym((u64)((x / p) % p), p);
}
static bool host_decide(const FqRow& R, u64 p, long long s) {   // R5f, written again on the host
    const u64 pfull = 2 * (u64)R.L + 1;
    if (p > pfull) return (s < 0 ? -s : s) <= (long long)R.L;
    return R.kind == FQ_KIND_T ? (s == 1 || s == -1) : s == 0;
}

struct RtPrep {   // the host derivation of the filter set-up (c_h by the division)
    int k;
    u64 ch;
    u32 f[4], W[2], T[FQ_NCLS], T2[FQ_NCLS];
};
static RtPrep host_prep(u64 p, const u64* q, int nomargin = -1) {
    RtPrep P;
    P.k = 64 - __builtin_clzll(p) - 32;
    const u64 ph = p >> P.k;
    P.ch = 0x7fffffffffffffffull / ph;
    for (int i = 0; i < 4; ++i) P.f[i] = (u32)(((q[i] >> P.k) * P.ch) >> 31);
    P.W[0] = (u32)(((u64)1000 * (P.ch + 1)) >> (31 + P.k)) + 1;
    P.W[1] = (u32)(((u64)65536 * (P.ch + 1)) >> (31 + P.k)) + 1;
    for (int c = 0; c < FQ_NCLS; ++c) {
        P.T[c] = P.W[FQ_CLS_L[c] == 65536u] + (c == nomargin ? 0u : FQ_CLS_MARGIN[c]);
        P.T2[c] = 2 * P.T[c];
    }
    return P;
}
static u32 host_phi(const FqRow& R, const u32* f) {
    u32 s = 0;
    for (int i = 0; i < 4; ++i) s += (u32)R.d[i] * f[i];
    return s;
}
// The contract of the generated filter for entry e under (mask, fam_on).
static bool host_contract(int e, const u32* f, const u32* T, const u32* T2, u32 mask, u32 fam_on) {
    const FqRow& R = FQ_ROW_TABLE[e];
    if ((R.supp & mask) != R.supp) return false;
    const u32 fb = 1u << R.family;
    const bool block = (fb & (FQ_FAM_W | FQ_FAM_T)) ? (fam_on & (FQ_FAM_W | FQ_FAM_T)) != 0 : (fam_on & fb) != 0;
    if (!block) return false;
    return (u32)(host_phi(R, f) + T[R.cls]) <= T2[R.cls];
}
static void host_contract_bits(const u32* f, const u32* T, const u32* T2, u32 mask, u32 fam_on, u32* bits) {
    for (int w = 0; w < FQ_SELW; ++w) bits[w] = 0;
    for (int e = 0; e < FQ_NROWS; ++e)
        if (host_contract(e, f, T, T2, mask, fam_on)) bits[e >> 5] |= 1u << (e & 31);
}
static FqSel sel_supported(unsigned mask) {
    FqSel s;
    for (int w = 0; w < FQ_SELW; ++w) s.w[w] = 0;
    s.fam_on = 0;
    for (int e = 0; e < FQ_NROWS; ++e)
        if ((FQ_ROW_TABLE[e].supp & mask) == FQ_ROW_TABLE[e].supp) {
            s.w[e >> 5] |= 1u << (e & 31);
            s.fam_on |= 1u << FQ_ROW_TABLE[e].family;
        }
    return s;
}

struct RtCount {   // pass / fail bookkeeping with the first few messages
    u64 fails = 0;
    std::string first;
    void fail(const std::string& m) {
        if (fails < 5) first += "\n  FAIL " + m;
        ++fails;
    }
};

static std::string rt_fmt(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static std::string rt_fmt(const char* fmt, ...) {
    char b[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    return b;
}

// ------------------------------------------------------------------------------------------------ R0b
static int rowtest_rcp(unsigned grid, unsigned tpb) {
    const double t0 = wall_s();
    const u64 nt = (u64)grid * tpb;
    u64* part = dev_alloc<u64>(3 * nt);
    FQ_LAUNCH(k_rcptest, grid, tpb, 0, nt, part);
    dev_sync();
    std::vector<u64> h(3 * nt);
    d2h(h.data(), part, h.size());
    dev_free(part);
    u64 ndiff = 0, first = 0, maxst = 0;
    for (u64 i = 0; i < nt; ++i) {
        if (h[3 * i] && (!first || h[3 * i + 1] < first)) first = h[3 * i + 1];
        ndiff += h[3 * i];
        maxst = std::max(maxst, h[3 * i + 2]);
    }
    const bool ok = ndiff == 0;
    printf("R0b F0 reciprocal route: %" PRIu64 " values of p_h in [2^31, 2^32) compared with the 64-bit division, "
           "%" PRIu64 " differences%s, largest number of integer correction steps %" PRIu64 " (model: 1), %.1f s\n",
           (u64)1 << 31, ndiff, ndiff ? rt_fmt(" (first p_h=%" PRIu64 ")", first).c_str() : "", maxst, wall_s() - t0);
    printf("RESULT: %s. rowtest --rcp-exhaustive (gate R0b): c_h by F0 %s the division for all 2^31 values of p_h, "
           "at most %" PRIu64 " integer step(s), build %s.\n", ok ? "PASS" : "FAIL", ok ? "equals" : "DIFFERS FROM",
           maxst, FQ_BUILD_KIND);
    return ok ? 0 : 1;
}

// ------------------------------------------------------------------------------------------------ R0
static int rowtest_main(const std::vector<u64>& primes, int red_nomargin, u64 seed, u64 per_prime, bool edges, u64 fp_samples,
                        u64 contract_random, unsigned grid, unsigned tpb) {
    const double t0 = wall_s();
    RtRng rng{seed};
    std::vector<u64> big, small;
    for (u64 p : primes) (p > FQ_ROWS_FILTER_MIN ? big : small).push_back(p);
    FqRow* d_table = dev_alloc<FqRow>(FQ_NROWS);
    h2d(d_table, FQ_ROW_TABLE, FQ_NROWS);
    bool all_ok = true;
    printf("ROWTEST table %s, %zu primes (%zu above 2^32, %zu below), seed %" PRIu64 ", per-prime %" PRIu64
           ", fp-samples %" PRIu64 ", build %s\n", FQ_ROWS_ID, primes.size(), big.size(), small.size(), seed, per_prime,
           fp_samples, FQ_BUILD_KIND);
    fflush(stdout);

    // ---------------------------------------------------------------- part A: adversarial quotient vectors
    if (edges) {
        RtCount A;
        FqSel selm[16];
        for (u32 m = 1; m <= 15; ++m) selm[m] = sel_supported(m);
        u64 ncases = 0, nrec_expected = 0;
        long long min_slack_cls[FQ_NCLS], min_slack_entry = LLONG_MAX;
        for (int c = 0; c < FQ_NCLS; ++c) min_slack_cls[c] = LLONG_MAX;
        u64 slack_p[FQ_NCLS] = {0, 0, 0, 0};
        int slack_e[FQ_NCLS] = {0, 0, 0, 0};
        long long slack_s[FQ_NCLS] = {0, 0, 0, 0};
        std::vector<FqRtCase> cs;
        std::vector<long long> want;
        const size_t BATCH = 1 << 15;
        FqRtCase* d_cs = dev_alloc<FqRtCase>(BATCH);
        FqRtOut* d_out = dev_alloc<FqRtOut>(BATCH);
        std::vector<FqRtOut> out(BATCH);
        auto flush = [&]() {
            if (cs.empty()) return;
            h2d(d_cs, cs.data(), cs.size());
            {
                const FqRtCase* dc = d_cs;
                u64 n = cs.size();
                const FqRow* dt = d_table;
                FqRtOut* dout = d_out;
                FQ_LAUNCH(k_rowtest, grid, tpb, 0, dc, n, dt, dout, red_nomargin);
                dev_sync();
            }
            d2h(out.data(), d_out, cs.size());
            for (size_t i = 0; i < cs.size(); ++i) {
                const FqRtCase& c = cs[i];
                const FqRtOut& o = out[i];
                const FqRow& R = FQ_ROW_TABLE[c.e];
                const RtPrep H = host_prep(c.p, c.q, red_nomargin);
                ++ncases;
                const std::string where = rt_fmt("p=%" PRIu64 " entry %s s=%lld", c.p, FQ_ROW_LABEL[c.e], want[i]);
                if (o.s != want[i]) A.fail(where + rt_fmt(": exact value %lld", o.s));
                bool prep_ok = o.ch == H.ch && o.W[0] == H.W[0] && o.W[1] == H.W[1];
                for (int j = 0; j < 4; ++j) prep_ok = prep_ok && o.f[j] == H.f[j];
                for (int j = 0; j < FQ_NCLS; ++j) prep_ok = prep_ok && o.T[j] == H.T[j];
                if (!prep_ok) A.fail(where + ": filter set-up differs from the host (c_h, f, W, T)");
                u32 hb[FQ_SELW];
                host_contract_bits(H.f, H.T, H.T2, 15, 15, hb);
                bool any = false;
                for (int w = 0; w < FQ_SELW; ++w) any = any || hb[w];
                if ((o.any15 != 0) != any) A.fail(where + ": generated any differs from the OR of the contract");
                for (u32 m = 1; m <= 15; ++m) {
                    const FqSel& s = selm[m];
                    for (int w = 0; w < FQ_SELW; ++w)
                        if (o.bits[m - 1][w] != (hb[w] & s.w[w])) {
                            A.fail(where + rt_fmt(": generated bits under mask %u differ from the contract", m));
                            break;
                        }
                }
                const long long sa = want[i] < 0 ? -want[i] : want[i];
                const bool inwin = sa <= (long long)R.L;   // p > 2^32 > pfull: the window decides
                const bool gbit = (hb[c.e >> 5] >> (c.e & 31)) & 1u;
                if (inwin) {
                    ++nrec_expected;
                    if (!gbit || !o.loop_pass || !o.rec) A.fail(where + rt_fmt(": in the window but generated=%d loop=%u record=%u", gbit, o.loop_pass, o.rec));
                    const long long z = (long long)(int)host_phi(R, H.f);
                    const long long az = z < 0 ? -z : z;
                    const long long sc = (long long)H.T[R.cls] - az;
                    const long long se = (long long)H.W[R.L == 65536u] + ((int)R.cls == red_nomargin ? 0 : (long long)R.margin) - az;
                    if (sc < min_slack_cls[R.cls]) {
                        min_slack_cls[R.cls] = sc; slack_p[R.cls] = c.p; slack_e[R.cls] = (int)c.e; slack_s[R.cls] = want[i];
                    }
                    if (se < min_slack_entry) min_slack_entry = se;
                    if (sc < 1 || se < 1) A.fail(where + rt_fmt(": slack %lld (class) %lld (entry) below 1", sc, se));
                } else if (o.rec) A.fail(where + ": outside the window but recorded");
            }
            cs.clear();
            want.clear();
        };
        // quotient pools: "down" values make q 2^32 / p exceed f the most (low k bits all ones, q near p - 1),
        // "up" values the least (low k bits zero, q_h = p_h, q near 0)
        auto pool = [&](u64 p, int k, bool down) -> u64 {
            const u64 ph = p >> k, lowmask = ((u64)1 << k) - 1;
            for (;;) {
                u64 q;
                const int pick = (int)rng.below(4);
                if (down) {
                    if (pick == 0) q = p - 1 - rng.below(4);
                    else if (pick == 1) q = (rng.below(ph) << k) | lowmask;
                    else if (pick == 2) q = ((ph - 1) << k) | lowmask;
                    else q = rng.below(p) | lowmask;
                } else {
                    if (pick == 0) q = rng.below(4);
                    else if (pick == 1) q = rng.below(ph + 1) << k;
                    else if (pick == 2) q = ph << k;
                    else q = rng.below(p) & ~lowmask;
                }
                if (q < p) return q;
            }
        };
        for (u64 p : big) {
            const int k = 64 - __builtin_clzll(p) - 32;
            for (u32 e = 0; e < FQ_NROWS; ++e) {
                const FqRow& R = FQ_ROW_TABLE[e];
                const long long L = R.L;
                const long long svals[10] = {-L, -L + 1, -1, 0, 1, L - 1, L, L + 1, -L - 1,
                                             rt_sym(rng.below(p), p)};
                int solve = -1;
                for (int i = 3; i >= 0; --i) if (R.d[i]) { solve = i; break; }
                for (int dir = 0; dir < 2; ++dir) {
                    for (long long s : svals) {
                        FqRtCase c;
                        c.p = p; c.e = e; c.pad = 0;
                        u64 acc = 0;   // sum over the free bases of d_i q_i mod p
                        for (int i = 0; i < 4; ++i) {
                            if (i == solve) continue;
                            if (!R.d[i]) { c.q[i] = rng.below(p); continue; }
                            const bool down = (R.d[i] > 0) == (dir == 0);
                            c.q[i] = pool(p, k, down);
                            acc = (acc + rt_mulmod(rt_mod_signed(R.d[i], p), c.q[i], p)) % p;
                        }
                        const u64 rhs = (rt_mod_signed(s, p) + p - acc) % p;
                        const u64 dinv = rt_powmod(rt_mod_signed(R.d[solve], p), p - 2, p);
                        c.q[solve] = rt_mulmod(rhs, dinv, p);
                        cs.push_back(c);
                        want.push_back(s);
                        if (cs.size() == BATCH) flush();
                    }
                }
            }
        }
        flush();
        dev_free(d_cs);
        dev_free(d_out);
        std::string sl;
        for (int c = 0; c < FQ_NCLS; ++c)
            sl += rt_fmt("%sclass %d: %lld (%s at p=%" PRIu64 ", s=%lld)", c ? ", " : "", c, min_slack_cls[c],
                         FQ_ROW_LABEL[slack_e[c]], slack_p[c], slack_s[c]);
        printf("R0 A edges: %" PRIu64 " cases (%zu primes above 2^32 x 217 entries x 10 values x 2 pool directions), "
               "%" PRIu64 " in the window: every exact value equal to the target, the set-up equal to the host's, the "
               "generated bits under all 15 masks equal to the contract, every window value passes both filters and is "
               "recorded, none outside: %s. Minimum slack T - |z| per class: %s. Minimum entry slack: %lld.%s\n",
               ncases, big.size(), nrec_expected, A.fails ? "FAIL" : "yes", sl.c_str(), min_slack_entry,
               A.first.c_str());
        fflush(stdout);
        all_ok = all_ok && A.fails == 0;
    }

    // ---------------------------------------------------------------- part B: the contract
    {
        RtCount B;
        std::vector<FqRtRaw> cs;
        const size_t BATCH = 1 << 16;
        FqRtRaw* d_cs = dev_alloc<FqRtRaw>(BATCH);
        FqRtRawOut* d_out = dev_alloc<FqRtRawOut>(BATCH);
        std::vector<FqRtRawOut> out(BATCH);
        u64 n_random = 0, n_placed = 0, n_pass_bits = 0;
        auto flush = [&]() {
            if (cs.empty()) return;
            h2d(d_cs, cs.data(), cs.size());
            {
                const FqRtRaw* dc = d_cs;
                u64 n = cs.size();
                FqRtRawOut* dout = d_out;
                FQ_LAUNCH(k_rowtest_contract, grid, tpb, 0, dc, n, dout);
                dev_sync();
            }
            d2h(out.data(), d_out, cs.size());
            for (size_t i = 0; i < cs.size(); ++i) {
                u32 hb[FQ_SELW];
                host_contract_bits(cs[i].f, cs[i].T, cs[i].T2, cs[i].mask, cs[i].fam_on, hb);
                bool any = false, same = true;
                for (int w = 0; w < FQ_SELW; ++w) {
                    any = any || hb[w];
                    same = same && hb[w] == out[i].bits[w];
                    n_pass_bits += __builtin_popcount(hb[w]);
                }
                if (!same) B.fail(rt_fmt("contract case mask %u fam_on %u: bits differ", cs[i].mask, cs[i].fam_on));
                if ((out[i].any != 0) != any) B.fail(rt_fmt("contract case mask %u fam_on %u: any differs", cs[i].mask, cs[i].fam_on));
            }
            cs.clear();
        };
        for (u64 i = 0; i < contract_random; ++i) {
            FqRtRaw c;
            for (int j = 0; j < 4; ++j) c.f[j] = (u32)rng.next();
            const int style = (int)(i % 4);
            for (int j = 0; j < FQ_NCLS; ++j) {
                c.T[j] = style == 0 ? (u32)rng.next() : (u32)rng.below(1u << (style == 1 ? 17 : style == 2 ? 31 : 8));
                c.T2[j] = style == 3 && rng.below(2) ? (u32)rng.next() : 2u * c.T[j];
            }
            c.mask = 1 + (u32)rng.below(15);
            c.fam_on = (u32)rng.below(16);
            cs.push_back(c);
            ++n_random;
            if (cs.size() == BATCH) flush();
        }
        for (int e = 0; e < FQ_NROWS; ++e) {
            const FqRow& R = FQ_ROW_TABLE[e];
            for (u32 m = 1; m <= 15; ++m)
                for (u32 fo = 0; fo < 16; ++fo)
                    for (int pass = 0; pass < 2; ++pass) {
                        FqRtRaw c;
                        u32 phi;
                        do {
                            for (int j = 0; j < 4; ++j) c.f[j] = (u32)rng.next();
                            phi = host_phi(R, c.f);
                        } while (phi < 2 || phi >= 0x7ffffff0u);
                        for (int j = 0; j < FQ_NCLS; ++j) { c.T[j] = (u32)rng.below(70000); c.T2[j] = 2 * c.T[j]; }
                        c.T[R.cls] = pass ? phi : phi - 1;   // phi + T = 2T (passes) or 2T + 1 (fails)
                        c.T2[R.cls] = 2 * c.T[R.cls];
                        c.mask = m;
                        c.fam_on = fo;
                        cs.push_back(c);
                        ++n_placed;
                        const bool want = pass && host_contract(e, c.f, c.T, c.T2, m, fo);
                        const bool sup = (R.supp & m) == R.supp;
                        const u32 fb = 1u << R.family;
                        const bool blk = (fb & (FQ_FAM_W | FQ_FAM_T)) ? (fo & (FQ_FAM_W | FQ_FAM_T)) != 0 : (fo & fb) != 0;
                        if (want != (pass && sup && blk))
                            B.fail(rt_fmt("placed case of %s: host contract inconsistent", FQ_ROW_LABEL[e]));
                        if (cs.size() == BATCH) flush();
                    }
        }
        flush();
        dev_free(d_cs);
        dev_free(d_out);
        printf("R0 B contract: %" PRIu64 " random inputs (random mask, fam_on, T and T2 of four styles) and %" PRIu64
               " placed inputs (217 entries x 15 masks x 16 fam_on x {Phi + T = 2T, 2T + 1}): generated bits and any "
               "equal to the contract evaluated on the host: %s (%" PRIu64 " passing bits seen).%s\n",
               n_random, n_placed, B.fails ? "FAIL" : "yes", n_pass_bits, B.first.c_str());
        fflush(stdout);
        all_ok = all_ok && B.fails == 0;
    }

    // ---------------------------------------------------------------- part C: true residues
    {
        RtCount C;
        std::vector<u64> ps = small;
        const size_t want_big = std::min<size_t>(50, big.size());
        for (size_t i = 0; i < want_big; ++i) ps.push_back(big[i * big.size() / want_big]);
        const u64 n = ps.size();
        std::vector<long long> hv((size_t)n * FQ_NROWS);
        for (u64 i = 0; i < n; ++i)
            for (int e = 0; e < FQ_NROWS; ++e) hv[(size_t)i * FQ_NROWS + e] = host_entry_value(FQ_ROW_DEF[e], ps[i]);
        u64* d_ps = dev_alloc<u64>(n);
        h2d(d_ps, ps.data(), n);
        long long* d_vals = dev_alloc<long long>((size_t)n * FQ_NROWS);
        u64* d_t = dev_alloc<u64>(4 * n);
        const u32 RECCAP = 1u << 20;
        u64* d_rec = dev_alloc<u64>(2 * (u64)RECCAP);
        u32* d_cnt = dev_alloc<u32>(1);
        u32* d_rbad = dev_alloc<u32>(1);
        u64* d_rbadp = dev_alloc<u64>(1);
        u64* d_rx = dev_alloc<u64>(n);
        std::vector<long long> vals((size_t)n * FQ_NROWS);
        std::vector<u64> tv(4 * n), rx(n);
        u64 n_vals = 0, n_rec_total = 0, n_small_exact = 0;
        // runs one launch, returns the sorted (p, e, s) records
        auto launch = [&](unsigned mask, int mode, const FqSel& sel, const FqRowFault& rf, u64 flip_p, u64 np,
                          u32& rbad, u64& rbadp) {
            dev_zero(d_cnt, 1);
            dev_zero(d_rbad, 1);
            const u64 big1 = ~(u64)0;
            h2d(d_rbadp, &big1, 1);
            const u64* dp = d_ps;
            const FqRow* dt = d_table;
            long long* dv = d_vals;
            u64* dtv = d_t;
            u64* dr = d_rec;
            u32* dc = d_cnt;
            u32* db = d_rbad;
            u64* dbp = d_rbadp;
            u64* drx = d_rx;
            const u32 cap = RECCAP;
            switch (mask) {
#define FQ_TC(M) case M: FQ_LAUNCH(k_rowtest_true<M>, grid, tpb, 0, dp, np, dt, mode, sel, rf, flip_p, dv, dtv, dr, dc, \
                                   cap, db, dbp, drx); break;
                FQ_TC(1) FQ_TC(2) FQ_TC(3) FQ_TC(4) FQ_TC(5) FQ_TC(6) FQ_TC(7) FQ_TC(8) FQ_TC(9) FQ_TC(10) FQ_TC(11)
                FQ_TC(12) FQ_TC(13) FQ_TC(14) FQ_TC(15)
#undef FQ_TC
            }
            dev_sync();
            u32 cnt = 0;
            d2h(&cnt, d_cnt, 1);
            d2h(&rbad, d_rbad, 1);
            d2h(&rbadp, d_rbadp, 1);
            if (cnt > RECCAP) { fprintf(stderr, "rowtest: record buffer overflow\n"); exit(5); }
            std::vector<u64> rb(2 * (size_t)cnt);
            d2h(rb.data(), d_rec, rb.size());
            std::vector<std::tuple<u64, u32, long long>> recs;
            for (u32 i = 0; i < cnt; ++i)
                recs.emplace_back(rb[2 * i], (u32)(rb[2 * i + 1] >> 32), (long long)(int)(u32)rb[2 * i + 1]);
            std::sort(recs.begin(), recs.end());
            return recs;
        };
        const FqRowFault none = {FQ_RF_NONE, 0, -1, 0};
        for (unsigned m = 1; m <= 15; ++m) {
            const FqSel sel = sel_supported(m);
            u32 rbad;
            u64 rbadp;
            auto recs1 = launch(m, 1, sel, none, 0, n, rbad, rbadp);
            d2h(vals.data(), d_vals, vals.size());
            d2h(tv.data(), d_t, tv.size());
            d2h(rx.data(), d_rx, rx.size());
            if (rbad) C.fail(rt_fmt("mask %u: residue guard fired on true residues (%u primes, first %" PRIu64 ")", m, rbad, rbadp));
            std::vector<std::tuple<u64, u32, long long>> want;
            for (u64 i = 0; i < n; ++i)
                for (int e = 0; e < FQ_NROWS; ++e) {
                    const FqRow& R = FQ_ROW_TABLE[e];
                    if ((R.supp & m) != R.supp) continue;
                    const long long h = hv[(size_t)i * FQ_NROWS + e];
                    ++n_vals;
                    if (vals[(size_t)i * FQ_NROWS + e] != h)
                        C.fail(rt_fmt("mask %u p=%" PRIu64 " %s: device value %lld, definition %lld", m, ps[i],
                                      FQ_ROW_LABEL[e], vals[(size_t)i * FQ_NROWS + e], h));
                    if (host_decide(R, ps[i], h)) want.emplace_back(ps[i], (u32)e, h);
                }
            std::sort(want.begin(), want.end());
            if (recs1 != want)
                C.fail(rt_fmt("mask %u mode 1: %zu records, the definition with R5f gives %zu", m, recs1.size(), want.size()));
            n_rec_total += want.size();
            for (u64 i = 0; i < n; ++i)
                if (ps[i] <= FQ_ROWS_FILTER_MIN && rx[i] != 1) C.fail(rt_fmt("p=%" PRIu64 " below 2^32 did not take the exact path", ps[i]));
            if (m == 15) {
                for (auto& w : want) if (std::get<0>(w) < 131074) {
                    const FqRow& R = FQ_ROW_TABLE[std::get<1>(w)];
                    if (std::get<0>(w) <= 2 * (u64)R.L + 1) ++n_small_exact;
                }
                for (int mode : {0, 2}) {
                    auto r2 = launch(m, mode, sel, none, 0, n, rbad, rbadp);
                    if (r2 != want) C.fail(rt_fmt("mask 15 mode %d: records differ from the definition", mode));
                }
            }
        }
        printf("R0 C true residues: %" PRIu64 " primes (%zu below 2^32 including every prime 11..2003, %zu above), all 15 "
               "masks: %" PRIu64 " supported (prime, entry) values from the frozen chains, M3 and the exact loop equal "
               "to the definition (u128 powers mod p^2): %s. Production path fq_rows_prime (mode 1, every supported entry "
               "selected) records = the definition with R5f, %" PRIu64 " records over the 15 masks, modes 0 and 2 the same "
               "under mask 15, %" PRIu64 " exact values at p <= 2L + 1 recorded (mask 15), every prime below 2^32 took "
               "the exact path.%s\n",
               n, small.size(), want_big, n_vals, C.fails ? "FAIL" : "yes", n_rec_total, n_small_exact, C.first.c_str());
        fflush(stdout);
        all_ok = all_ok && C.fails == 0;

        // residue guard and faults (positive controls, must fire)
        RtCount G;
        {
            std::vector<u64> one = {1000003, 1093, 13};
            h2d(d_ps, one.data(), one.size());
            const FqSel sel = sel_supported(15);
            u32 rbad;
            u64 rbadp;
            auto r = launch(15, 1, sel, none, 1000003, 3, rbad, rbadp);
            d2h(tv.data(), d_t, 12);
            bool rec_at_flip = false;
            for (auto& x : r) rec_at_flip = rec_at_flip || std::get<0>(x) == 1000003;
            if (!(rbad == 1 && rbadp == 1000003 && tv[1] == 16109806864799854630ull && !rec_at_flip))
                G.fail(rt_fmt("residue guard: rbad=%u first=%" PRIu64 " t_3=%" PRIu64 " record at the flipped prime %d", rbad,
                              rbadp, tv[1], (int)rec_at_flip));
            auto has = [](const std::vector<std::tuple<u64, u32, long long>>& v, u64 p, int e) {
                for (auto& x : v) if (std::get<0>(x) == p && (int)std::get<1>(x) == e) return true;
                return false;
            };
            int eW2 = 0, eT6 = -1, eT8 = -1;
            for (int e = 0; e < FQ_NROWS; ++e) {
                if (!strcmp(FQ_ROW_LABEL[e], "W2")) eW2 = e;
                if (!strcmp(FQ_ROW_LABEL[e], "T6")) eT6 = e;
                if (!strcmp(FQ_ROW_LABEL[e], "T8")) eT8 = e;
            }
            auto clean = launch(15, 1, sel, none, 0, 3, rbad, rbadp);
            if (!has(clean, 1093, eW2) || !has(clean, 13, eT6)) G.fail("clean controls W2 at 1093, T6 at 13 missing");
            FqRowFault fv = {FQ_RF_ROWVAL, (u32)eW2, -1, 1093};
            auto rv = launch(15, 1, sel, fv, 0, 3, rbad, rbadp);
            if (has(rv, 1093, eW2) || rv.size() + 1 != clean.size()) G.fail("rowval W2 at 1093 did not remove exactly that record");
            FqRowFault fm = {FQ_RF_ROWMISS, (u32)eT6, -1, 13};
            auto rm = launch(15, 1, sel, fm, 0, 3, rbad, rbadp);
            if (has(rm, 13, eT6) || rm.size() + 1 != clean.size()) G.fail("rowmiss T6 at 13 did not remove exactly that record");
            FqSel selw = sel;
            for (int e = 0; e < FQ_NROWS; ++e) if (FQ_ROW_TABLE[e].family != 0) selw.w[e >> 5] &= ~(1u << (e & 31));
            selw.fam_on = FQ_FAM_W;
            FqRowFault fl = {FQ_RF_SELLEAK, (u32)eT8, -1, 1093};
            auto rl = launch(15, 1, selw, fl, 0, 3, rbad, rbadp);
            auto rw = launch(15, 1, selw, none, 0, 3, rbad, rbadp);
            bool leak_only = has(rl, 1093, eT8) && rl.size() == rw.size() + 1;
            for (auto& x : rw) leak_only = leak_only && FQ_ROW_TABLE[std::get<1>(x)].family == 0;
            if (!leak_only) G.fail("selleak T8 at 1093 under --rows W did not add exactly that record");
            h2d(d_ps, ps.data(), n);
        }
        printf("R0 C positive controls: the residue guard fires on the frozen residue fault (bit 0 of r_3 at p=1000003 "
               "gives t_3=16109806864799854630 >= p, rbad=1, no record there), rowval and rowmiss remove exactly their "
               "record, selleak adds exactly its record outside the selection: %s.%s\n", G.fails ? "FAIL" : "yes",
               G.first.c_str());
        fflush(stdout);
        all_ok = all_ok && G.fails == 0;
        dev_free(d_ps); dev_free(d_vals); dev_free(d_t); dev_free(d_rec); dev_free(d_cnt); dev_free(d_rbad);
        dev_free(d_rbadp); dev_free(d_rx);
    }

    // ---------------------------------------------------------------- part D: random vectors, modes, rates
    if (!big.empty()) {
        RtCount D;
        const FqSel sel = sel_supported(15);
        const u32 RECCAP = 1u << 20;
        u64* d_rec = dev_alloc<u64>(6 * (u64)RECCAP);
        u32* d_cnt = dev_alloc<u32>(3);
        const size_t BATCH = 1 << 16;
        FqRtRand* d_cs = dev_alloc<FqRtRand>(BATCH);
        FqRtRandOut* d_out = dev_alloc<FqRtRandOut>(BATCH);
        std::vector<FqRtRand> cs;
        std::vector<FqRtRandOut> out(BATCH);
        u64 n_modes = 0, n_fp = 0, n_rec_modes = 0, n_planted = 0;
        const int NB = 3;   // bands: k <= 4, 5 <= k <= 16, k >= 17
        u64 b_n[NB] = {0, 0, 0}, b_any[NB] = {0, 0, 0}, b_cls_fp[NB] = {0, 0, 0}, b_ent_fp[NB] = {0, 0, 0},
            b_rec[NB] = {0, 0, 0};
        auto band = [](u64 p) { const int k = 64 - __builtin_clzll(p) - 32; return k <= 4 ? 0 : k <= 16 ? 1 : 2; };
        auto host_records = [&](const FqRtRand& c, std::vector<std::tuple<u64, u32, long long>>& v) {
            int nr = 0;
            for (int e = 0; e < FQ_NROWS; ++e) {
                const FqRow& R = FQ_ROW_TABLE[e];
                u64 acc = 0;
                for (int i = 0; i < 4; ++i) acc = (acc + rt_mulmod(rt_mod_signed(R.d[i], c.p), c.q[i], c.p)) % c.p;
                const long long s = rt_sym(acc, c.p);
                if (host_decide(R, c.p, s)) { v.emplace_back(c.p, (u32)e, s); ++nr; }
            }
            return nr;
        };
        auto run = [&](int all_modes) {
            if (cs.empty()) return;
            dev_zero(d_cnt, 3);
            h2d(d_cs, cs.data(), cs.size());
            {
                const FqRtRand* dc = d_cs;
                u64 n = cs.size();
                const FqRow* dt = d_table;
                u64* dr = d_rec;
                u32* dcn = d_cnt;
                FqRtRandOut* dout = d_out;
                const u32 cap = RECCAP;
                FQ_LAUNCH(k_rowtest_modes, grid, tpb, 0, dc, n, dt, sel, all_modes, dr, dcn, cap, dout);
                dev_sync();
            }
            d2h(out.data(), d_out, cs.size());
            u32 cnt[3];
            d2h(cnt, d_cnt, 3);
            std::vector<std::tuple<u64, u32, long long>> got[3], want;
            for (int m = 0; m < 3; ++m) {
                if (!all_modes && m != 1) continue;
                if (cnt[m] > RECCAP) { fprintf(stderr, "rowtest: record buffer overflow\n"); exit(5); }
                std::vector<u64> rb(2 * (size_t)cnt[m]);
                d2h(rb.data(), d_rec + 2 * (u64)RECCAP * m, rb.size());
                for (u32 i = 0; i < cnt[m]; ++i)
                    got[m].emplace_back(rb[2 * i], (u32)(rb[2 * i + 1] >> 32), (long long)(int)(u32)rb[2 * i + 1]);
                std::sort(got[m].begin(), got[m].end());
            }
            for (size_t i = 0; i < cs.size(); ++i) {
                const int b = band(cs[i].p);
                int nr = 0;
                if (all_modes || out[i].any || out[i].nloop) nr = host_records(cs[i], want);
                if (!all_modes) {   // rates from the plain random draws (--fp-samples) only
                ++b_n[b];
                b_any[b] += out[i].any;
                b_rec[b] += nr > 0;
                if (out[i].any && nr == 0) ++b_cls_fp[b];
                if (out[i].nloop && nr == 0) ++b_ent_fp[b];
                }
                if (nr > 0 && (!out[i].any || !out[i].nloop)) D.fail(rt_fmt("p=%" PRIu64 ": a record that a filter missed", cs[i].p));
            }
            std::sort(want.begin(), want.end());
            if (got[1] != want) D.fail(rt_fmt("mode 1 records (%zu) differ from the host's (%zu)", got[1].size(), want.size()));
            if (all_modes && (got[0] != want || got[2] != want)) D.fail("modes 0 / 2 records differ from the host's");
            if (all_modes) n_rec_modes += want.size();
            cs.clear();
        };
        for (u64 p : big)
            for (u64 j = 0; j < per_prime; ++j) {
                FqRtRand c;
                c.p = p;
                for (int i = 0; i < 4; ++i) c.q[i] = rng.below(p);
                if (j & 1) {   // planted: a random entry at a random s in [-L - 50, L + 50], so most draws are records
                    const u32 e = (u32)rng.below(FQ_NROWS);
                    const FqRow& R = FQ_ROW_TABLE[e];
                    const long long s = (long long)rng.below(2 * (u64)R.L + 101) - (long long)R.L - 50;
                    int solve = -1;
                    for (int i = 3; i >= 0; --i) if (R.d[i]) { solve = i; break; }
                    u64 acc = 0;
                    for (int i = 0; i < 4; ++i)
                        if (i != solve) acc = (acc + rt_mulmod(rt_mod_signed(R.d[i], p), c.q[i], p)) % p;
                    const u64 rhs = (rt_mod_signed(s, p) + p - acc) % p;
                    c.q[solve] = rt_mulmod(rhs, rt_powmod(rt_mod_signed(R.d[solve], p), p - 2, p), p);
                    ++n_planted;
                }
                cs.push_back(c);
                ++n_modes;
                if (cs.size() == BATCH) run(1);
            }
        run(1);
        for (u64 j = 0; j < fp_samples; ++j) {
            FqRtRand c;
            c.p = big[j % big.size()];
            for (int i = 0; i < 4; ++i) c.q[i] = rng.below(c.p);
            cs.push_back(c);
            ++n_fp;
            if (cs.size() == BATCH) run(0);
        }
        run(0);
        dev_free(d_rec); dev_free(d_cnt); dev_free(d_cs); dev_free(d_out);
        printf("R0 D modes: %" PRIu64 " quotient vectors (%" PRIu64 " per prime above 2^32, %" PRIu64 " of them planted with one entry near its window): records of modes 0, 1 "
               "and 2 identical and equal to the host's exact evaluation (%" PRIu64 " records): %s.\n", n_modes, per_prime, n_planted,
               n_rec_modes, D.fails ? "FAIL" : "yes");
        u64 tn = 0, tc = 0, te = 0;
        for (int b = 0; b < NB; ++b) {
            tn += b_n[b]; tc += b_cls_fp[b]; te += b_ent_fp[b];
            printf("R0 D rates, band %s: %" PRIu64 " draws, generated filter passed %" PRIu64 ", records %" PRIu64
                   ", false positives per prime: class filter %.3g, loop filter %.3g\n",
                   b == 0 ? "k <= 4" : b == 1 ? "5 <= k <= 16" : "k >= 17", b_n[b], b_any[b], b_rec[b],
                   b_n[b] ? (double)b_cls_fp[b] / b_n[b] : 0.0, b_n[b] ? (double)b_ent_fp[b] / b_n[b] : 0.0);
        }
        printf("R0 D rates, all %" PRIu64 " draws: false positives per prime %.3g (class filter, predicted 8.1e-5) and "
               "%.3g (loop filter, predicted 2.2e-5).%s\n", tn, tn ? (double)tc / tn : 0.0, tn ? (double)te / tn : 0.0,
               D.first.c_str());
        fflush(stdout);
        all_ok = all_ok && D.fails == 0;
    }
    dev_free(d_table);
    printf("RESULT: %s. rowtest (gate R0): table %s, %zu primes, parts A (edges%s), B (contract), C (true residues, "
           "guard, faults), D (modes, rates), %.1f s, build %s.\n", all_ok ? "PASS" : "FAIL", FQ_ROWS_ID, primes.size(),
           edges ? "" : " skipped", wall_s() - t0, FQ_BUILD_KIND);
    return all_ok ? 0 : 1;
}

static int mode_rowtest(int argc, char** argv) {
    u64 seed = 20261212, per_prime = 64, fp_samples = 2000000, contract_random = 1000000, threads = 4;
    long long red_nomargin = -1;
    bool edges = false, rcp = false;
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        auto num = [&]() -> u64 {
            u64 v;
            if (i + 1 >= argc || !parse_num(argv[++i], v)) die("rowtest: bad or missing number");
            return v;
        };
        if (k == "--seed") seed = num();
        else if (k == "--per-prime") per_prime = num();
        else if (k == "--fp-samples") fp_samples = num();
        else if (k == "--contract-random") contract_random = num();
        else if (k == "--threads") threads = num();
        else if (k == "--edges") edges = true;
        else if (k == "--red-nomargin") red_nomargin = (long long)num();   // red arm: class margin 0 in part A
        else if (k == "--rcp-exhaustive") rcp = true;
        else die(("rowtest: unknown option " + k).c_str());
    }
    if (threads < 1 || threads > 64) die("--threads must be 1..64");
    emu_threads = (int)threads;
#ifdef EMU
    const unsigned grid = 4 * (unsigned)threads, tpb = 64;
#else
    const unsigned grid = 1024, tpb = 256;
#endif
    if (rcp) return rowtest_rcp(rcp ? grid * 4 : grid, tpb);
    std::vector<u64> primes;
    char line[128];
    while (fgets(line, sizeof line, stdin)) {
        char* e = line + strlen(line);
        while (e > line && (e[-1] == '\n' || e[-1] == '\r' || e[-1] == ' ')) *--e = 0;
        if (!*line) continue;
        u64 p;
        if (!parse_num(line, p)) die("rowtest: bad number in the prime list");
        if (p < 11 || p >= FQ_DEV_PMAX || !(p & 1)) die("rowtest: primes must satisfy 11 <= p < 2^60");
        primes.push_back(p);
    }
    if (primes.empty()) die("rowtest: no primes on stdin");
    return rowtest_main(primes, (int)red_nomargin, seed, per_prime, edges, fp_samples, contract_random, grid, tpb);
}

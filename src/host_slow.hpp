// host_slow.hpp - host-only exact arithmetic of fqgpu (2026-12-10): the slow path on canonical residues with
// unsigned __int128 double-and-add (no Montgomery, no division in the multiplication), used for p <= 7, for list
// entries p >= 2^60, and for the re-check of every hit on the definition (p+k)^(p-1) mod p^2. Ported from fqfamily
// (public_a355959/src/fq_arith.hpp slow_*, fq_family.hpp fam_slow, fam_derived, fam_slow_confirm).
// Verification discipline: independent of the device chains (other representation, other algorithm), exact.
#pragma once
#include <cstdint>
#include <string>

typedef unsigned __int128 u128;

static inline u128 slow_addmod(u128 x, u128 y, u128 m) {   // x, y < m < 2^127
    u128 s = x + y;
    return (s >= m) ? s - m : s;
}
static inline u128 slow_mulmod(u128 a, u128 b, u128 m) {   // a, b < m, left to right over the bits of b
    u128 r = 0;
    for (int i = 127; i >= 0; --i) {
        r = slow_addmod(r, r, m);
        if ((b >> i) & 1) r = slow_addmod(r, a, m);
    }
    return r;
}
static inline u128 slow_powmod(u128 base, uint64_t e, u128 m) {
    u128 result = 1 % m, b = base % m;
    while (e) {
        if (e & 1) result = slow_mulmod(result, b, m);
        b = slow_mulmod(b, b, m);
        e >>= 1;
    }
    return result;
}

static const uint64_t FQ_BASES[4] = {2, 3, 5, 7};

// b^p mod p^2 for b = 2, 3, 5, 7 (any p >= 2, p < 2^63).
static inline void host_slow_residues(uint64_t p, u128* r) {
    u128 m = (u128)p * p;
    for (int j = 0; j < 4; ++j) r[j] = slow_powmod(FQ_BASES[j] % m, p, m);
}

// The definition: (p + k)^(p - 1) == 1 (mod p^2).
static inline bool host_definition(uint64_t p, unsigned k) {
    u128 m = (u128)p * p;
    return slow_powmod(((u128)p + k) % m, p - 1, m) == 1 % m;
}

static inline uint64_t host_inv64(uint64_t x) {
    uint64_t y = x;
    for (int i = 0; i < 5; ++i) y *= 2 - x * y;
    return y;
}

// k^p mod p^2 for k = 2..10 from canonical r[0..3] (bases 2, 3, 5, 7), p >= 11, by t_ab == a t_b + b t_a (mod p).
static inline void host_derived(uint64_t p, const u128* r, u128* out) {
    uint64_t pinv = host_inv64(p);
    uint64_t t2 = (uint64_t)(r[0] - 2) * pinv, t3 = (uint64_t)(r[1] - 3) * pinv, t5 = (uint64_t)(r[2] - 5) * pinv;
    u128 tk[11] = {0};
    tk[4] = ((u128)t2 * 4) % p;
    tk[6] = ((u128)t3 * 2 + (u128)t2 * 3) % p;
    tk[8] = ((u128)t2 * 12) % p;
    tk[9] = ((u128)t3 * 6) % p;
    tk[10] = ((u128)t5 * 2 + (u128)t2 * 5) % p;
    out[2] = r[0]; out[3] = r[1]; out[5] = r[2]; out[7] = r[3];
    for (int k : {4, 6, 8, 9, 10}) out[k] = (u128)k + (u128)p * tk[k];
}
// The same for p <= 7 directly.
static inline void host_derived_direct(uint64_t p, u128* out) {
    u128 m = (u128)p * p;
    for (unsigned k = 2; k <= 10; ++k) out[k] = slow_powmod((u128)k % m, p, m);
}

// Hit mask for any p < 2^63 by the definition for p <= 7 and by the slow residues otherwise (host path), restricted
// to the k in kmask.
static inline unsigned host_hits(uint64_t p, const u128* r, unsigned kmask) {
    unsigned h = 0;
    if (p <= 7) {
        for (unsigned k = 2; k <= 10; ++k) if (((kmask >> k) & 1) && host_definition(p, k)) h |= 1u << k;
        return h;
    }
    u128 d[11];
    host_derived(p, r, d);
    for (unsigned k = 2; k <= 10; ++k) if (((kmask >> k) & 1) && d[k] == (u128)k + p) h |= 1u << k;
    return h;
}

static inline std::string u128_str(u128 x) {
    if (x == 0) return "0";
    char buf[64];
    int i = 63;
    buf[i] = 0;
    while (x) { buf[--i] = (char)('0' + (int)(x % 10)); x /= 10; }
    return std::string(buf + i);
}

static inline uint64_t host_mod61(u128 x) {
    const uint64_t M = ((uint64_t)1 << 61) - 1;
    uint64_t s = ((uint64_t)x & M) + ((uint64_t)(x >> 61) & M) + (uint64_t)(x >> 122);
    s = (s & M) + (s >> 61);
    return (s >= M) ? s - M : s;
}

#!/usr/bin/env python3
"""Random primes for gate E1: N primes spread over [11, 2^60) (bit lengths 4..60 equally often, uniform inside a
bit length), plus fixed edge cases (the smallest primes above 10, the largest primes below 2^32, 2^59, 2^60, the
known large terms of A355959..A355965). With --edge-only-high it writes instead the numbers the host slow path
handles in `list`: 2, 3, 5, 7 and primes in [2^60, 2^63).

Usage: python3 gen_primes.py N SEED OUT [--edge-only-high]
Standard library only. Primality by deterministic Miller-Rabin (a proof below 3.3 * 10^24).
Verification discipline: exact integer arithmetic only.
"""
import random
import sys

SMALL = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)


def is_prime(n):
    if n < 2:
        return False
    for q in SMALL:
        if n % q == 0:
            return n == q
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in SMALL:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def prev_primes(x, count):
    out, n = [], x - 1
    while len(out) < count:
        if is_prime(n):
            out.append(n)
        n -= 1
    return out


def main():
    n, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    high = "--edge-only-high" in sys.argv[4:]
    rng = random.Random(seed)
    ps = []
    if high:
        ps += [2, 3, 5, 7]
        ps += prev_primes(1 << 61, 3) + prev_primes(1 << 62, 3) + prev_primes(1 << 63, 3)
        nxt, c = 1 << 60, 0
        while c < 3:
            if is_prime(nxt):
                ps.append(nxt)
                c += 1
            nxt += 1
        while len(ps) < n:
            p = rng.randrange(1 << 60, 1 << 63) | 1
            if is_prime(p):
                ps.append(p)
    else:
        ps += [11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
        ps += prev_primes(1 << 32, 5) + prev_primes(1 << 59, 5) + prev_primes(1 << 60, 10)
        ps += [45827, 1574773, 259933847, 31446553, 1016476523, 8918351831, 7445287, 332698495781,
               36810363184579, 800011]
        while len(ps) < n:
            bits = rng.randrange(4, 61)
            lo = max(11, 1 << (bits - 1))
            hi = min(1 << bits, 1 << 60)
            p = rng.randrange(lo, hi) | 1
            if p < (1 << 60) and is_prime(p):
                ps.append(p)
    with open(out, "w", encoding="ascii") as f:
        for p in ps:
            f.write("%d\n" % p)
    print("RESULT: wrote %d primes to %s (min %d, max %d, seed %d)" % (len(ps), out, min(ps), max(ps), seed))


if __name__ == "__main__":
    main()

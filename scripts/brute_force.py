#!/usr/bin/env python3
"""Brute force from the definition: every prime p < N and every k = 2..10 with (p + k)^(p - 1) == 1 (mod p^2).

No lemma is used: pow(p + k, p - 1, p^2) is computed for every prime and every k. Standard library only.

Usage: python3 brute_force.py [N (default 10^7)] [--jobs J]
Output: one line "k=K: p1, p2, ..." per k, then a RESULT line.
Verification discipline: the OEIS definition, evaluated directly with exact integers.
"""
import math
import multiprocessing
import sys
import time

KS = range(2, 11)
S = None  # the sieve, shared with the worker processes by fork


def sieve(n):
    s = bytearray([1]) * n
    s[0:2] = b"\x00\x00"
    for i in range(2, math.isqrt(n - 1) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(range(i * i, n, i)))
    return s


def work(bounds):
    lo, hi = bounds
    out = []
    for p in range(lo, hi):
        if S[p]:
            m = p * p
            for k in KS:
                if pow(p + k, p - 1, m) == 1:
                    out.append((k, p))
    return out


def main():
    global S
    argv = sys.argv[1:]
    jobs = 1
    if "--jobs" in argv:
        i = argv.index("--jobs")
        jobs = int(argv[i + 1])
        del argv[i:i + 2]
    n = int(float(argv[0])) if argv else 10 ** 7
    t0 = time.time()
    S = sieve(n)
    step = max(1, n // (8 * jobs))
    chunks = [(lo, min(n, lo + step)) for lo in range(0, n, step)]
    if jobs > 1:
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            parts = pool.map(work, chunks)
    else:
        parts = [work(c) for c in chunks]
    hits = sorted(h for part in parts for h in part)
    for k in KS:
        print("k=%d: %s" % (k, ", ".join(str(p) for kk, p in hits if kk == k) or "(none)"))
    print("RESULT: %d primes below %d, %d pairs (k, p) with (p+k)^(p-1) == 1 (mod p^2), %.1f s" %
          (sum(S), n, len(hits), time.time() - t0))


if __name__ == "__main__":
    main()

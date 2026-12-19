#!/usr/bin/env python3
"""Prime list of gate R0 of the rows add-on (PLAN_ROWS_V2 section 8, R0).

Writes on stdout, one prime per line:
  - for every bit length l = 33..60 the first prime above 2^(l-1) and the last prime below 2^l (56 edge primes),
    asserted against the plan's table (2^(l-1) + a, 2^l - b),
  - 60 random primes in (2^32, 2^60) (seeded),
  - every prime 11 <= p <= 2003,
  - 30 random primes in (2003, 131073),
  - 170 random primes below 2^32 (above 131073).
Primality by deterministic Miller-Rabin (bases 2..37, a proof below 3.3 * 10^24).

Usage: python3 gen_r0_primes.py SEED > r0_primes.txt   (the RESULT line goes to stderr)
Standard library only.
Verification discipline: the edge primes are asserted against the plan's independently computed table.
"""
import random
import sys

EDGE = {  # l: (a, b) with first prime 2^(l-1) + a, last prime 2^l - b (PLAN_ROWS_V2 8 R0)
    33: (15, 9), 34: (17, 41), 35: (25, 31), 36: (53, 5), 37: (31, 25), 38: (9, 45), 39: (7, 7),
    40: (23, 87), 41: (15, 21), 42: (27, 11), 43: (15, 57), 44: (29, 17), 45: (7, 55), 46: (59, 21),
    47: (15, 115), 48: (5, 59), 49: (21, 81), 50: (69, 27), 51: (55, 129), 52: (21, 47), 53: (21, 111),
    54: (5, 33), 55: (159, 55), 56: (3, 5), 57: (81, 13), 58: (9, 27), 59: (69, 55), 60: (131, 93),
}


def is_prime(n):
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for q in small:
        if n % q == 0:
            return n == q
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small:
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


def rand_prime(rng, lo, hi):
    while True:
        x = rng.randrange(lo, hi) | 1
        if lo < x < hi and is_prime(x):
            return x


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261212
    rng = random.Random(seed)
    out = []
    for l in range(33, 61):
        a = 1
        while not is_prime(2 ** (l - 1) + a):
            a += 2
        b = 1
        while not is_prime(2 ** l - b):
            b += 2
        assert (a, b) == EDGE[l], (l, a, b, EDGE[l])
        out += [2 ** (l - 1) + a, 2 ** l - b]
    above = set(out)
    while len(above) < 56 + 60:
        above.add(rand_prime(rng, 2 ** 32, 2 ** 60))
    out = sorted(above)
    small = [p for p in range(11, 2004) if is_prime(p)]
    mid = set()
    while len(mid) < 30:
        mid.add(rand_prime(rng, 2004, 131073))
    low = set()
    while len(low) < 170:
        low.add(rand_prime(rng, 131074, 2 ** 32))
    allp = sorted(set(small) | mid | low) + out
    sys.stdout.write("".join("%d\n" % p for p in allp))
    sys.stderr.write("RESULT: PASS. %d primes: %d edge + %d random above 2^32, %d in [11, 2003], %d in (2003, 131073), "
                     "%d below 2^32 above 131073, edge table equal to the plan (seed %d)\n"
                     % (len(allp), 56, len(out) - 56, len(small), len(mid), len(low), seed))


if __name__ == "__main__":
    main()

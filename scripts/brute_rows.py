#!/usr/bin/env python3
"""Brute force of the rows add-on from the definitions: every entry, every prime 11 <= p < N, rule R5f.

Independent of scripts/gen_rows.py: the entry set and the recording rule are rebuilt here from the rules of
DESIGN.md section 7 (PLAN_ROWS_V2 sections 1, 2 M5(f), 3.1) by this script's own code, and every value is computed from the
entry's definition with Python's pow modulo p^2 (no Fermat-quotient linear form, no lemma):

  W<a>        a 7-smooth in [2, 1000]:       a^(p-1) == 1 + p v (mod p^2)
  R<n>/<d>    n = d + 1, both 7-smooth, d >= 2: n^(p-1) == d^(p-1) (1 + p v) (mod p^2)
  S3-2-1, S5-3-2, P3..P10:                    sum_j l_j j^p - sum_j l_j j == p v (mod p^2)
  T<a>        a 7-smooth in [2, 100]:         a^p == a + p v (mod p^2)

with v taken as the symmetric residue s, |s| <= (p-1)/2. Window L = 65536 for W3, W5, W7, else 1000. Rule R5f:
(p, entry) is a record iff p > 2L + 1 and |s| <= L, or p <= 2L + 1 and s is exact (0 for W, R, S, -1 or +1 for T).

Usage:
  python3 brute_rows.py N [--jobs J]   records of every prime 11 <= p < N, one line each, sorted by (p, entry):
                                       "BRUTE p=<p> row=<label> L=<L> v=<s> exact=<0|1>", then a RESULT line with the
                                       counts per family, the exact count, the number of values R5f dropped (values
                                       at p <= 2L + 1 that are not exact, a negative control) and the positive
                                       controls (named exact values that must be records). Progress on stderr.
  python3 brute_rows.py --table-only [--rows-json PATH]
                                       compares this script's entry set (label, L, def, pfull, exact) with
                                       rows/rows.json, exit 1 on any difference.
Standard library only.
Verification discipline: the definitions evaluated directly with exact integers; the entry set and the rule rebuilt
independently of the generator.
"""
import json
import math
import multiprocessing
import os
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ------------------------------------------------------------------------------------------------ own entry set
def smooth7(n):
    """1 if n > 0 has no prime factor above 7."""
    for q in (2, 3, 5, 7):
        while n % q == 0:
            n //= q
    return n == 1


def own_entries():
    """(label, family, L, definition) in the table order of PLAN_ROWS_V2 3.1, rebuilt from the decided rules."""
    ents = []
    for a in range(2, 1001):
        if smooth7(a):
            ents.append(("W%d" % a, "W", 65536 if a in (3, 5, 7) else 1000, ("W", a)))
    # consecutive 7-smooth pairs by a plain scan (the largest is 4374, 4375, Lehmer 1964): scan to 10^6
    for d in range(2, 10 ** 6):
        if smooth7(d) and smooth7(d + 1):
            ents.append(("R%d/%d" % (d + 1, d), "R", 1000, ("R", d + 1, d)))
    lam_sums = [("S3-2-1", {3: 1, 2: -1, 1: -1}), ("S5-3-2", {5: 1, 3: -1, 2: -1})]
    lam_sums += [("P%d" % n, {j: 1 for j in range(1, n + 1)}) for n in range(3, 11)]
    for label, lam in lam_sums:
        ents.append((label, "S", 1000, ("S", tuple(sorted(lam.items())))))
    for a in range(2, 101):
        if smooth7(a):
            ents.append(("T%d" % a, "T", 1000, ("T", a)))
    return ents


ENTS = own_entries()


def exact_set(fam):
    return (-1, 1) if fam == "T" else (0,)


def def_json(d):
    if d[0] in ("W", "T"):
        return {"type": d[0], "a": d[1]}
    if d[0] == "R":
        return {"type": "R", "num": d[1], "den": d[2]}
    return {"type": "S", "lambda": {str(j): c for j, c in d[1]}}


# ------------------------------------------------------------------------------------------------ evaluation
def values(p):
    """Symmetric value s of every entry at the prime p (p >= 11), by the definitions."""
    m = p * p
    h = (p - 1) // 2
    out = []
    pw = {}   # j^p mod m for the sum rows
    for label, fam, L, d in ENTS:
        if d[0] == "W":
            x = pow(d[1], p - 1, m)
            v = ((x - 1) // p) % p
        elif d[0] == "R":
            x = pow(d[1], p - 1, m) * pow(pow(d[2], p - 1, m), -1, m) % m
            v = ((x - 1) // p) % p
        elif d[0] == "T":
            x = pow(d[1], p, m)
            v = ((x - d[1]) // p) % p
        else:
            tot = 0
            for j, c in d[1]:
                if j not in pw:
                    pw[j] = pow(j, p, m)
                tot += c * (pw[j] - j)
            assert tot % p == 0
            v = (tot // p) % p
        out.append(v if v <= h else v - p)
    return out


S = None


def sieve(n):
    s = bytearray([1]) * n
    s[0:2] = b"\x00\x00"
    for i in range(2, math.isqrt(n - 1) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(range(i * i, n, i)))
    return s


def work(bounds):
    lo, hi = bounds
    recs = []
    dropped = 0
    nprimes = 0
    for p in range(max(lo, 11), hi):
        if not S[p]:
            continue
        nprimes += 1
        for i, s in enumerate(values(p)):
            label, fam, L, d = ENTS[i]
            ex = s in exact_set(fam)
            if p > 2 * L + 1:
                if abs(s) <= L:
                    recs.append((p, i, s, ex))
            elif ex:
                recs.append((p, i, s, ex))
            else:
                dropped += 1
    return recs, dropped, nprimes


# Positive controls (PLAN_ROWS_V2 8 R1): exact values that must be records.
CONTROLS = [("W2", 1093), ("W2", 3511), ("W3", 11), ("W5", 20771), ("W5", 40487), ("W6", 66161), ("W6", 534851),
            ("W7", 491531), ("W10", 487), ("W12", 2693), ("W12", 123653), ("W14", 29), ("W14", 353), ("W15", 29131),
            ("W18", 37), ("W18", 331), ("W18", 33923), ("W20", 281), ("W20", 46457), ("W30", 160541),
            ("W35", 1613), ("W35", 3571), ("W40", 11), ("W40", 17), ("W40", 307), ("W40", 66431), ("R3/2", 23),
            ("S3-2-1", 179), ("S3-2-1", 619), ("S3-2-1", 17807), ("S5-3-2", 19)]
FAMILY_HITS = [(6, 13), (9, 13), (10, 13), (9, 19), (5, 23), (10, 41), (6, 47), (10, 97), (7, 229), (4, 257),
               (7, 701), (10, 809), (10, 1151), (8, 1531), (10, 1657)]


def run(n, jobs):
    global S
    t0 = time.time()
    S = sieve(n)
    nchunks = max(100, 8 * jobs)
    step = max(1, -(-n // nchunks))
    chunks = [(lo, min(n, lo + step)) for lo in range(0, n, step)]
    parts = []
    done = 0
    pool = multiprocessing.get_context("fork").Pool(jobs) if jobs > 1 else None
    it = pool.imap(work, chunks) if pool else map(work, chunks)
    for part in it:
        parts.append(part)
        done += 1
        el = time.time() - t0
        sys.stderr.write("PROGRESS %5.1f%% chunks=%d/%d primes=%d records=%d dropped_by_R5f=%d elapsed=%.0fs eta=%.0fs\n"
                         % (100.0 * done / len(chunks), done, len(chunks), sum(x[2] for x in parts),
                            sum(len(x[0]) for x in parts), sum(x[1] for x in parts), el,
                            el * (len(chunks) - done) / done))
        sys.stderr.flush()
    if pool:
        pool.close()
        pool.join()
    recs = [r for part in parts for r in part[0]]
    recs.sort(key=lambda r: (r[0], r[1]))
    dropped = sum(x[1] for x in parts)
    nprimes = sum(x[2] for x in parts)
    w = sys.stdout.write
    for p, i, s, ex in recs:
        w("BRUTE p=%d row=%s L=%d v=%d exact=%d\n" % (p, ENTS[i][0], ENTS[i][2], s, 1 if ex else 0))
    fam = {"W": 0, "R": 0, "S": 0, "T": 0}
    for p, i, s, ex in recs:
        fam[ENTS[i][1]] += 1
    nex = sum(1 for r in recs if r[3])
    have = {(ENTS[i][0], p): (s, ex) for p, i, s, ex in recs if ex}
    want = list(CONTROLS) + [("T%d" % k, p) for k, p in FAMILY_HITS]
    miss = [(lab, p) for lab, p in want if p < n and (lab, p) not in have]
    tvals = [(lab, p) for lab, p in want if lab.startswith("T") and p < n and have.get((lab, p), (None,))[0] != 1]
    ok = not miss and not tvals
    w("RESULT: %s. %d primes 11 <= p < %d, %d entries, %d records under R5f (W %d, R %d, S %d, T %d), exact %d, "
      "dropped by R5f %d (values at p <= 2L+1 that are not exact), positive controls %d of %d present as exact "
      "records%s, %.1f s\n" % (
          "PASS" if ok else "FAIL", nprimes, n, len(ENTS), len(recs), fam["W"], fam["R"], fam["S"], fam["T"], nex,
          dropped, len([x for x in want if x[1] < n]) - len(miss), len([x for x in want if x[1] < n]),
          "" if ok else " MISSING %s T-not-plus-one %s" % (miss, tvals), time.time() - t0))
    return 0 if ok else 1


def table_only(path):
    with open(path, "rb") as f:
        tab = json.loads(f.read().decode("ascii"))
    mine = []
    for label, fam, L, d in ENTS:
        mine.append(json.dumps({"label": label, "L": L, "def": def_json(d), "pfull": 2 * L + 1,
                                "exact": list(exact_set(fam))}, sort_keys=True))
    theirs = [json.dumps({"label": x["label"], "L": x["L"], "def": x["def"], "pfull": x["pfull"],
                          "exact": x["exact"]}, sort_keys=True) for x in tab["entries"]]
    a, b = set(mine), set(theirs)
    order = mine == theirs
    rule = tab.get("record_rule") == "R5f"
    for x in sorted(a - b)[:10]:
        print("only here: %s" % x)
    for x in sorted(b - a)[:10]:
        print("only in rows.json: %s" % x)
    ok = a == b and len(mine) == len(theirs) and rule
    print("RESULT: %s. brute_rows --table-only: %d entries here, %d in %s, (label, L, def, pfull, exact) sets %s, "
          "same order %s, record_rule %s" % ("PASS" if ok else "FAIL", len(mine), len(theirs), path,
                                             "EQUAL" if a == b else "DIFFERENT", "yes" if order else "no",
                                             tab.get("record_rule")))
    return 0 if ok else 1


def main():
    argv = sys.argv[1:]
    path = os.path.join(ROOT, "rows", "rows.json")
    if "--rows-json" in argv:
        i = argv.index("--rows-json")
        path = argv[i + 1]
        del argv[i:i + 2]
    if "--table-only" in argv:
        sys.exit(table_only(path))
    jobs = 1
    if "--jobs" in argv:
        i = argv.index("--jobs")
        jobs = int(argv[i + 1])
        del argv[i:i + 2]
    n = int(float(argv[0])) if argv else 10 ** 7
    sys.exit(run(n, jobs))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Gates E2, E4, E5, E7 helper: compares the journal lines of two runs interval by interval.

Usage: python3 compare_journals.py A[.gz] B[.gz] [--same-intervals | --merge [--subset]] [--label TEXT]

For every interval [a, b) of journal A (lines with status "done"; duplicates of one interval in one file must agree)
the same interval must be in journal B, with the same prime count, the same checksum rs<b> for every base b that is
on in A's line ("bases", absent = "2357", the fqfamily journals) and the same hits h<k> for every k whose bases are
on in A's line. In A, the bases that are off must have rs<b> = 0 and the k that are not searched n<k> = 0, h<k> = [].
With --same-intervals the two journals must also have exactly the same set of intervals (gate E7: the union of a
killed and resumed run against an uninterrupted run). With --merge an interval of A that is not a line of B may be
matched by several lines of B that tile it exactly, summed (a long GPU line against fqfamily lines of 10^10, whose
threads work one interval each). With --subset the intervals of A that B does not cover are skipped and counted
(a sample of a production journal checked against fqfamily runs on a few of its intervals), at least one must be
compared. Prints one RESULT line, exit 0 iff everything agrees.
Verification discipline: exact comparison of integers, no tolerance.
"""
import gzip
import json
import sys

KS = tuple(range(2, 11))
BASES = (2, 3, 5, 7)
K_BASES = {2: {2}, 3: {3}, 4: {2}, 5: {5}, 6: {2, 3}, 7: {7}, 8: {2}, 9: {3}, 10: {2, 5}}


def load(path):
    by_iv, conflicts, n = {}, [], 0
    with (gzip.open(path, "rt", encoding="ascii") if path.endswith(".gz") else open(path, encoding="ascii")) as f:
        for s in f:
            s = s.strip()
            if not s:
                continue
            try:
                d = json.loads(s)
            except ValueError:
                continue
            if d.get("status") != "done":
                continue
            n += 1
            key = (d["a"], d["b"])
            if key in by_iv:
                old = by_iv[key]
                fields = ["primes", "bases"] + ["rs%d" % b for b in BASES] + ["h%d" % k for k in KS]
                if any(old.get(f) != d.get(f) for f in fields):
                    conflicts.append(key)
            else:
                by_iv[key] = d
    return by_iv, conflicts, n


def merged_line(B, a, b):
    """The lines of B that tile [a, b) exactly, summed (primes added, checksums added mod 2^61 - 1, hits joined,
    bases intersected), or None when they do not tile it."""
    parts = sorted((k, d) for k, d in B.items() if a <= k[0] and k[1] <= b)
    pos = a
    for k, _ in parts:
        if k[0] != pos:
            return None
        pos = k[1]
    if pos != b or not parts:
        return None
    m = (1 << 61) - 1
    on = set("2357")
    out = {"a": a, "b": b, "primes": 0}
    for bb in BASES:
        out["rs%d" % bb] = 0
    for k in KS:
        out["h%d" % k] = []
        out["n%d" % k] = 0
    for _, d in parts:
        on &= set(d.get("bases", "2357"))
        out["primes"] += d["primes"]
        for bb in BASES:
            out["rs%d" % bb] = (out["rs%d" % bb] + d["rs%d" % bb]) % m
        for k in KS:
            out["h%d" % k] = out["h%d" % k] + d["h%d" % k]
            out["n%d" % k] += d["n%d" % k]
    out["bases"] = "".join(c for c in "2357" if c in on)
    return out


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    same_iv = "--same-intervals" in sys.argv
    merge = "--merge" in sys.argv
    subset = "--subset" in sys.argv
    nmerged, nskipped = 0, 0
    label = ""
    if "--label" in sys.argv:
        label = sys.argv[sys.argv.index("--label") + 1]
        args = [x for x in args if x != label]
    pa, pb = args[0], args[1]
    A, ca, na = load(pa)
    B, cb, nb = load(pb)
    bad = []
    if ca or cb:
        bad.append("conflicting duplicate lines: %s %s" % (ca, cb))
    for key in sorted(A):
        d = A[key]
        on = {int(c) for c in d.get("bases", "2357")}
        for b in BASES:
            if b not in on and d["rs%d" % b] != 0:
                bad.append("%s: rs%d of an off base is not 0" % (key, b))
        for k in KS:
            if not K_BASES[k] <= on and (d["n%d" % k] != 0 or d["h%d" % k]):
                bad.append("%s: k=%d not searched but has hits" % (key, k))
        e = B.get(key)
        if e is None and merge:
            e = merged_line(B, key[0], key[1])
            if e is not None:
                nmerged += 1
        if e is None and subset:
            nskipped += 1
            continue
        if e is None:
            bad.append("%s: interval missing in %s" % (key, pb))
            continue
        if not on <= {int(c) for c in e.get("bases", "2357")}:
            bad.append("%s: the line of %s does not compute every base on in %s" % (key, pb, pa))
            continue
        fields = ["primes"] + ["rs%d" % b for b in BASES if b in on] + \
                 ["h%d" % k for k in KS if K_BASES[k] <= on] + ["n%d" % k for k in KS if K_BASES[k] <= on]
        for fld in fields:
            if d[fld] != e[fld]:
                bad.append("%s: %s differs: %s vs %s" % (key, fld, d[fld], e[fld]))
    if same_iv:
        extra = sorted(set(B) - set(A))
        if extra:
            bad.append("%d intervals only in %s, first %s" % (len(extra), pb, extra[:3]))
    for x in bad[:20]:
        print("  " + x)
    if subset and nskipped == len(A):
        bad.append("no interval of %s is covered by %s" % (pa, pb))
    primes = sum(A[k]["primes"] for k in A)
    hits = sorted((k, p) for d in A.values() for k in KS for p in d["h%d" % k])
    if subset:
        print("  --subset: %d of %d intervals of %s compared, %d not covered by %s and skipped (the totals below are "
              "over all intervals of %s)" % (len(A) - nskipped, len(A), pa, nskipped, pb, pa))
    status = "PASS" if not bad else "FAIL"
    print("RESULT: %s%s. %d intervals of %s (%d done lines) compared with %s (%d done lines): %d primes, hits %s, "
          "%s" % (status, (" " + label) if label else "", len(A), pa, na, pb, nb, primes,
                  ", ".join("k%d:%d" % h for h in hits) or "none",
                  "every interval identical (primes, checksums of the bases on, hits of the k searched)%s" % (" (%d matched by merged lines of B)" % nmerged if nmerged else "")
                  if not bad else "%d differences" % len(bad)))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())

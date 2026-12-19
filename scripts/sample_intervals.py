#!/usr/bin/env python3
"""Prints N intervals "a b" drawn at random (reproducible from SEED) from the lines with status "done" of a journal,
one per line, for a sample check of a production journal against fqfamily_cpu (README, "Scope").
With LO, only the lines with a >= LO are drawn from.

Usage: python3 sample_intervals.py JOURNAL[.gz] N [SEED (default 20261211)] [LO (default 0)]
Verification discipline: reads the journal only, exact integers.
"""
import gzip
import json
import random
import sys


def parse_num(s):
    """123, 1e14 or 2^60 as an exact integer."""
    if "e" in s:
        m, e = s.split("e")
        return int(m) * 10 ** int(e)
    if "^" in s:
        b, e = s.split("^")
        return int(b) ** int(e)
    return int(s)


def main():
    path, n = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261211
    lo = parse_num(sys.argv[4]) if len(sys.argv) > 4 else 0
    ivs = set()
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="ascii") as f:
        for s in f:
            try:
                d = json.loads(s)
            except ValueError:
                continue
            if d.get("status") == "done" and d["a"] >= lo:
                ivs.add((d["a"], d["b"]))
    for a, b in sorted(random.Random(seed).sample(sorted(ivs), min(n, len(ivs)))):
        print(a, b)


if __name__ == "__main__":
    main()

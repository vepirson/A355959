#!/usr/bin/env python3
"""Gate E1 / E8 helper: residue listings ("p r2 r3 r5 r7 r4 r6 r8 r9 r10", k^p mod p^2) of one or more programs for
the same list of primes, compared line by line with Python's pow(k, p, p^2) and with each other.

Usage: python3 compare_residues.py LIST OUT1 [OUT2 ...]
LIST is the input file (one number per line), each OUT the listing a program printed for it (fqgpu list, fqfamily
list), in input order. Prints one RESULT line, exit 0 iff every line of every listing equals Python pow.
Verification discipline: exact integers, Python pow is the reference.
"""
import sys

KS = (2, 3, 5, 7, 4, 6, 8, 9, 10)


def main():
    lst = [int(s) for s in open(sys.argv[1], encoding="ascii") if s.strip()]
    outs = sys.argv[2:]
    bad = 0
    for path in outs:
        rows = [s.split() for s in open(path, encoding="ascii") if s.strip()]
        if len(rows) != len(lst):
            print("%s: %d lines for %d inputs" % (path, len(rows), len(lst)))
            bad += 1
            continue
        nbad = 0
        for p, row in zip(lst, rows):
            want = [str(p)] + [str(pow(k, p, p * p)) for k in KS]
            if row != want:
                nbad += 1
                if nbad <= 5:
                    print("%s: p=%d DIFFERENT: got %s want %s" % (path, p, row, want))
        print("%s: %d lines, %d differ from Python pow" % (path, len(rows), nbad))
        bad += nbad
    status = "PASS" if bad == 0 else "FAIL"
    print("RESULT: %s. %d primes (%d to %d), %d listings, every k^p mod p^2 for k = 2..10 %s Python pow" %
          (status, len(lst), min(lst), max(lst), len(outs), "equal to" if not bad else "NOT all equal to"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

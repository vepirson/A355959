#!/usr/bin/env python3
"""Writes the two base-2 result files from the records of the run, and re-checks every event of the second one by
its definition with exact integer arithmetic.

Usage: python3 scripts/rows_base2_results.py [--records FILE] [--out DIR]
  --records  the records file (default certificate/rows.journal.records.gz)
  --out      the folder for the two files (default results)
Writes  DIR/records_base2.tsv      per base-2 row: records, exact records, the exact ones as p:v
        DIR/rows_base2_zeros.tsv   a, sign, p, note for the T<a> records with v = +1 (sign +) or v = -1 (sign -),
                                   a = 2, 4, 8, 16, 32, 64
Each event is re-checked: p prime (deterministic Miller-Rabin with the first 13 primes, a proof below 3.3 * 10^24)
and (p + a)^(p-1) == 1 (mod p^2) for sign +, (p - a)^(p-1) == 1 (mod p^2) for sign -, by Python's pow. Each exact W
record (v = 0) is re-checked by (2^j)^(p-1) == 1 (mod p^2). Prints one RESULT line, exit 0 iff every check holds.
Standard library only.
Verification discipline: exact integer arithmetic only, every printed event re-checked by its definition, the run's
records file only read.
"""
import argparse
import gzip
import os
import re
import sys

A_LIST = (2, 4, 8, 16, 32, 64)
W_ROWS = ["W%d" % (2 ** j) for j in range(1, 10)]
T_ROWS = ["T%d" % a for a in A_LIST]
ROWS = W_ROWS + T_ROWS
RX = re.compile(r"^NEAR p=(\d+) row=(\S+) L=(\d+) v=(-?\d+) exact=([01]) run=\S+ ok$")

ZEROS_HEADER = """\
# Primes 11 <= p < 10^16 with (p + a)^(p-1) == 1 (mod p^2) (sign +) or (p - a)^(p-1) == 1 (mod p^2)
# (sign -), for a = 2, 4, 8, 16, 32, 64: the records of the rows T<a> with value +1 or -1 in
# certificate/rows.journal.records.gz, written by scripts/rows_base2_results.py, which re-checks every p below by
# the definition with exact integer arithmetic. The program records every value with |v| <= 1000 of these rows, so
# the lists are complete for 11 <= p < 10^16 if the program is correct: scripts/check_journal.py checks every record
# by its definition and the records of every journal line against its counts and checksum, which catches a lost
# or altered record but not one the program never found (as for the family hits). Below 10^7 the records equal a
# brute force by the definition. Primes p < 11 are outside the rows and not listed, although some of them satisfy
# these relations (for example p = 5, a = 2, sign +, the term 5 of A355959). Sign + with a = 2, 4, 8 gives the
# terms p >= 11 of A355959, of k = 4 (no OEIS entry) and of A355963.
# As linear forms in q_p(2), T2 = 2 q_p(2) equals W4 and T4 = 8 q_p(2) equals W256.
# A line with the note "trivial: p - a = +-1" holds for every p, because (+-1)^(p-1) = 1.
a\tsign\tp\tnote
"""

RECORDS_HEADER = """\
# Records of the 15 base-2 rows for 11 <= p < 10^16 in certificate/rows.journal.records.gz, written by
# scripts/rows_base2_results.py: the number of records (|v| <= 1000, only the exact values for p <= 2001), the exact
# ones (v = 0 for W, v = +1 or -1 for T) as p:v.
row\trecords\texact\texact_p_v
"""


def is_prime(n):
    """Deterministic Miller-Rabin with the first 13 primes as bases: a proof for n < 3.3 * 10^24."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=os.path.join("certificate", "rows.journal.records.gz"))
    ap.add_argument("--out", default="results")
    o = ap.parse_args()
    per = {lab: [0, []] for lab in ROWS}
    events = {(s, a): [] for s in "+-" for a in A_LIST}
    nlines, other, bad = 0, 0, []
    opener = gzip.open if o.records.endswith(".gz") else open
    with opener(o.records, "rt", encoding="ascii") as f:
        for s in f:
            s = s.rstrip("\n")
            if not s:
                continue
            m = RX.match(s)
            if not m:
                bad.append("unparsed line: %s" % s[:80])
                continue
            nlines += 1
            p, row, v, ex = int(m.group(1)), m.group(2), int(m.group(4)), int(m.group(5))
            if row not in per:
                other += 1
                continue
            per[row][0] += 1
            if ex:
                per[row][1].append((p, v))
            if row in T_ROWS and v in (1, -1):
                events[("+" if v == 1 else "-", int(row[1:]))].append(p)
    for key in events:
        events[key].sort()
        sgn, a = key
        for p in events[key]:
            m = p * p
            base = (p + a) if sgn == "+" else (p - a)
            if not (11 <= p < 10 ** 16 and is_prime(p) and pow(base % m, p - 1, m) == 1):
                bad.append("event %s a=%d p=%d fails its definition" % (sgn, a, p))
    for lab, (_, exl) in per.items():
        for p, v in exl:
            if lab in T_ROWS and v not in (1, -1):
                bad.append("%s p=%d: exact T record with v=%d" % (lab, p, v))
            if lab in W_ROWS:
                j = W_ROWS.index(lab) + 1
                if v != 0 or pow(2 ** j, p - 1, p * p) != 1:
                    bad.append("%s p=%d: exact W record fails its definition" % (lab, p))
    n_ev = sum(len(x) for x in events.values())
    n_ex_t = sum(len(per[lab][1]) for lab in T_ROWS)
    if n_ev != n_ex_t:
        bad.append("%d events but %d exact T records" % (n_ev, n_ex_t))
    os.makedirs(o.out, exist_ok=True)
    ntriv = 0
    with open(os.path.join(o.out, "rows_base2_zeros.tsv"), "w", encoding="ascii", newline="\n") as f:
        f.write(ZEROS_HEADER)
        for a in A_LIST:
            for sgn in "+-":
                for p in events[(sgn, a)]:
                    triv = sgn == "-" and abs(p - a) == 1
                    ntriv += triv
                    f.write("%d\t%s\t%d\t%s\n" % (a, sgn, p, "trivial: p - a = +-1" if triv else "-"))
    with open(os.path.join(o.out, "records_base2.tsv"), "w", encoding="ascii", newline="\n") as f:
        f.write(RECORDS_HEADER)
        for lab in ROWS:
            n, exl = per[lab]
            f.write("%s\t%d\t%d\t%s\n" % (lab, n, len(exl), ",".join("%d:%d" % pv for pv in sorted(exl)) or "-"))
    for x in bad[:20]:
        print("  " + x)
    print("RESULT: %s. %s: %d record lines, %d of the 15 base-2 rows, %d of other rows, %d exact records, %d T events "
          "(%d trivial) each prime and true by the definition, wrote %s and %s" % (
              "PASS" if not bad else "FAIL", o.records, nlines, sum(x[0] for x in per.values()), other,
              sum(len(x[1]) for x in per.values()), n_ev, ntriv, os.path.join(o.out, "records_base2.tsv"),
              os.path.join(o.out, "rows_base2_zeros.tsv")))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())

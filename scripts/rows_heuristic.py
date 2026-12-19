#!/usr/bin/env python3
"""Record counts of the rows add-on against the heuristic (PLAN_ROWS_V2 section 8, gate R6).

If the values of an entry behave like uniform residues mod p, the chance that |sym(v)| <= L at a prime p is
(2L + 1)/p, so the expected number of records of the entry on [x, y) is mu = (2L + 1)(ln ln y - ln ln x) (Mertens),
valid when x > 2L + 1 for every entry (rule R5f then records the whole window at every prime). For every entry of
the table the script counts the records n with x <= p < y in the records file and computes z = (n - mu)/sqrt(mu).
PASS iff every entry has |z| < ZMAX (default 5). The entries are correlated (W4 is a function of W2, T<a> of W<a>),
so the aggregate (sum of n against sum of mu) is reported, not tested.

Usage:
  python3 rows_heuristic.py --records FILE [FILE ...] --lo X --hi Y [--zmax 5] [--rows-json PATH]
Prints per family the counts and the extreme z, the ten entries with the largest |z|, one RESULT line, exit 0 iff
PASS. Standard library only.
Verification discipline: a statistical sanity check (the exact checks are the checker's); the window L of each
entry is read from rows/rows.json, the counts from the records file by exact parsing.
"""
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rows_spec  # noqa: E402

REC_RE = re.compile(r"^NEAR p=([0-9]+) row=(\S+) L=([0-9]+) v=(-?[0-9]+) exact=([01]) run=\S+ ok$")


def parse_num(s):
    s = s.strip()
    if "^" in s:
        a, b = s.split("^")
        return int(a) ** int(b)
    if "e" in s.lower():
        a, b = s.lower().split("e")
        return int(a) * 10 ** int(b)
    return int(s)


def main():
    argv = sys.argv[1:]
    files, opts = [], {}
    i = 0
    while i < len(argv):
        if argv[i] == "--records":
            i += 1
            while i < len(argv) and not argv[i].startswith("--"):
                files.append(argv[i])
                i += 1
            continue
        if argv[i] in ("--lo", "--hi", "--zmax", "--rows-json") and i + 1 < len(argv):
            opts[argv[i]] = argv[i + 1]
            i += 2
            continue
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    if not files or "--lo" not in opts or "--hi" not in opts:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    table = rows_spec.load_table(opts.get("--rows-json", rows_spec.DEFAULT_JSON))
    lo, hi = parse_num(opts["--lo"]), parse_num(opts["--hi"])
    zmax = float(opts.get("--zmax", "5"))
    obj = table.obj["entries"]
    Ls = [x["L"] for x in obj]
    if lo <= max(2 * L + 1 for L in Ls):
        print("rows_heuristic: --lo must exceed 2L + 1 for every entry (%d)" % max(2 * L + 1 for L in Ls),
              file=sys.stderr)
        sys.exit(2)
    n = [0] * table.n
    seen = set()
    bad = 0
    for path in files:
        with open(path, encoding="ascii") as f:
            for s in f:
                m = REC_RE.match(s.rstrip("\n"))
                if not m:
                    if s.startswith("NEAR"):
                        bad += 1
                    continue
                p = int(m.group(1))
                if not lo <= p < hi or m.group(2) not in table.index:
                    continue
                key = (p, m.group(2))
                if key in seen:
                    continue
                seen.add(key)
                n[table.index[m.group(2)]] += 1
    ll = math.log(math.log(hi)) - math.log(math.log(lo))
    rows = []
    for e in range(table.n):
        mu = (2 * Ls[e] + 1) * ll
        rows.append(((n[e] - mu) / math.sqrt(mu), e, n[e], mu))
    fam = {}
    for z, e, c, mu in rows:
        f = table.family[e]
        a = fam.setdefault(f, [0, 0.0, 99.0, -99.0])
        a[0] += c
        a[1] += mu
        a[2] = min(a[2], z)
        a[3] = max(a[3], z)
    for f in "WRST":
        if f in fam:
            c, mu, zlo, zhi = fam[f]
            print("family %s: %d records, expected %.1f, z per entry from %.2f to %.2f" % (f, c, mu, zlo, zhi))
    worst = sorted(rows, key=lambda r: -abs(r[0]))
    for z, e, c, mu in worst[:10]:
        print("  %-12s L=%-6d records %-6d expected %9.1f z %+.2f" % (table.labels[e], Ls[e], c, mu, z))
    nbig = sum(1 for r in rows if abs(r[0]) >= zmax)
    tot, totmu = sum(n), sum(r[3] for r in rows)
    ok = nbig == 0 and bad == 0
    print("RESULT: %s. rows_heuristic on [%d, %d): %d records in %d entries, expected %.1f (aggregate z %+.2f, "
          "correlated, not tested), mu = %.1f for L = 1000 and %.1f for L = 65536, largest |z| %.2f (%s), %d entries "
          "with |z| >= %g%s." % ("PASS" if ok else "FAIL", lo, hi, tot, table.n, totmu,
                                 (tot - totmu) / math.sqrt(totmu), 2001 * ll, 131073 * ll, abs(worst[0][0]),
                                 table.labels[worst[0][1]], nbig, zmax,
                                 "" if not bad else ", %d malformed record lines" % bad))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

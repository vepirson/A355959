#!/usr/bin/env python3
"""Compares record sets of the rows add-on (PLAN_ROWS_V2 sections 6 and 8: gates R1, R3, R7, R9).

A record is identified by (p, label, v) (erratum B3-1: the run id is provenance only and never compared). Inputs are
records files of fqgpu ("NEAR p=<p> row=<label> L=<L> v=<v> exact=<0|1> run=<run> ok") or the output of
brute_rows.py ("BRUTE p=<p> row=<label> L=<L> v=<v> exact=<0|1>"), in any mix.

Usage:
  python3 compare_records.py A B [C ...] [--lo X] [--hi Y] [--journal J] [--rows-json PATH]
      every file's record set (restricted to X <= p < Y when given) must be identical to the first one's, with the
      same L and exact flag per record. Prints the counts of the first file per family (W, R, S with the P rows, T)
      and its exact count, the first differences (only in A / only in B, up to 10 each), one RESULT line, exit 0 iff
      everything agrees.
  python3 compare_records.py A --journal J [--lo X] [--hi Y]
      (one records file) for every journal line that carries the rows keys: the records with a <= p < b whose entry
      is in the line's rsel must match its rn, rnw, rnr, rns, rnt, rnx and its checksum rcs (sum over the records of
      (p mod M61) * (((id + 1) << 32) | (v mod 2^32)) mod M61, M61 = 2^61 - 1), else "records file and journal disagree
      for [a, b)". A quick stand-in for item R5 of the checker (scripts/check_journal.py has the full checks).
  python3 compare_records.py --restrict J A B [C ...]
      (gate R9 ii) the first file A restricted to the records that some rows line of the journal J selects (a <= p < b
      and the entry in the line's rsel) must equal every other file exactly (the others are not restricted).
  python3 compare_records.py --expect-missing A B [C ...] [--min-missing N] [--missing-family F]
      (gate R7, red arm) every other file must be a strict subset of A: no record added, no value changed, at least
      N (default 10) records of A missing, and every missing record of family F (default T). RESULT PASS iff so.
Strict parsing: a malformed line fails unless the next line is a REPAIR_TORN_LINE marker. NEAR_REJECTED_BY_SLOW_PATH
lines are counted and reported (they are never records). Two records with the same (p, label) and different v in one
file fail ("conflicting records"), identical ones are one record (set semantics). Labels are checked against
rows/rows.json (rows_spec.py's loader, which re-derives every entry from its definition).
Standard library only.
Verification discipline: exact comparison of integer sets, no tolerance; the checksum is recomputed here from the
records file, independently of the C++ program.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rows_spec  # noqa: E402  (independent table loader and spec grammar)

M61 = (1 << 61) - 1
REC_RE = re.compile(r"^(NEAR|BRUTE) p=([0-9]+) row=([A-Za-z0-9/\-]+) L=([0-9]+) v=(-?[0-9]+) exact=([01])"
                    r"(?: run=(\S+) ok)?$")


def family_of(label):
    return {"W": "W", "R": "R", "S": "S", "P": "S", "T": "T"}[label[0]]


def load(path, table, lo, hi):
    """-> (dict (p, label) -> (v, L, exact), info dict)."""
    recs = {}
    info = {"lines": 0, "rejected": [], "malformed": [], "conflicts": [], "repairs": 0}
    with open(path, encoding="ascii") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    for i, s in enumerate(lines):
        if s.startswith("RESULT") or s.startswith("REPAIR_TORN_LINE "):
            if s.startswith("REPAIR_TORN_LINE "):
                info["repairs"] += 1
            continue
        if s.startswith("NEAR_REJECTED_BY_SLOW_PATH "):
            info["rejected"].append(s)
            continue
        m = REC_RE.match(s)
        bad = m is None or (m.group(1) == "NEAR" and m.group(7) is None) or (m.group(1) == "BRUTE" and m.group(7))
        if not bad and m.group(3) not in table.index:
            bad = True
        if bad:
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if not nxt.startswith("REPAIR_TORN_LINE "):
                info["malformed"].append("%s:%d: %s" % (path, i + 1, s[:120]))
            continue
        info["lines"] += 1
        p, lab, L, v, ex = int(m.group(2)), m.group(3), int(m.group(4)), int(m.group(5)), int(m.group(6))
        if (lo is not None and p < lo) or (hi is not None and p >= hi):
            continue
        key = (p, lab)
        val = (v, L, ex)
        if key in recs and recs[key] != val:
            info["conflicts"].append("(%d, %s): %s and %s" % (p, lab, recs[key], val))
            continue
        recs[key] = val
    return recs, info


def counts(recs):
    c = {"W": 0, "R": 0, "S": 0, "T": 0}
    nx = 0
    for (p, lab), (v, L, ex) in recs.items():
        c[family_of(lab)] += 1
        nx += ex
    return c, nx


def describe(recs):
    c, nx = counts(recs)
    return "%d records (W %d, R %d, S %d, T %d), exact %d" % (len(recs), c["W"], c["R"], c["S"], c["T"], nx)


def parse_num(s):
    s = s.strip()
    for sep in ("e", "E"):
        if sep in s:
            a, b = s.split(sep)
            return int(a) * 10 ** int(b)
    if "^" in s:
        a, b = s.split("^")
        return int(a) ** int(b)
    return int(s)


def check_journal(path, recs, table):
    """Per rows line of the journal: counts and checksum of the claimed records. -> (n_lines, failures)."""
    fails = []
    nl = 0
    with open(path, encoding="ascii") as f:
        for s in f:
            s = s.strip()
            if not s:
                continue
            try:
                J = json.loads(s)
            except ValueError:
                continue
            if "rows" not in J:
                continue
            nl += 1
            a, b = J["a"], J["b"]
            rsel = int(J["rsel"], 16)
            mine = [(p, lab, v) for (p, lab), (v, L, ex) in recs.items()
                    if a <= p < b and (rsel >> table.index[lab]) & 1]
            c = {"W": 0, "R": 0, "S": 0, "T": 0}
            nx = 0
            cs = 0
            for p, lab, v in mine:
                c[family_of(lab)] += 1
                i = table.index[lab]
                kind_t = table.family[i] == "T"
                nx += 1 if ((v in (-1, 1)) if kind_t else v == 0) else 0
                cs = (cs + (p % M61) * (((i + 1) << 32) | (v & 0xffffffff))) % M61
            got = {"rn": len(mine), "rnw": c["W"], "rnr": c["R"], "rns": c["S"], "rnt": c["T"], "rnx": nx, "rcs": cs}
            diff = [k for k in got if J.get(k) != got[k]]
            if diff:
                fails.append("records file and journal disagree for [%d, %d): %s" % (
                    a, b, ", ".join("%s journal %s file %s" % (k, J.get(k), got[k]) for k in diff)))
    return nl, fails


def journal_selection(path, table):
    """[(a, b, rsel)] of the journal lines that carry the rows keys (any status)."""
    out = []
    with open(path, encoding="ascii") as f:
        for s in f:
            s = s.strip()
            if not s:
                continue
            try:
                J = json.loads(s)
            except ValueError:
                continue
            if "rsel" in J:
                out.append((J["a"], J["b"], int(J["rsel"], 16)))
    return out


def restrict(recs, sel, table):
    return {k: val for k, val in recs.items()
            if any(a <= k[0] < b and (rsel >> table.index[k[1]]) & 1 for a, b, rsel in sel)}


def expect_missing(argv, sets, nmin, fam):
    """Red arm: every other set is a strict subset of the first, missing >= nmin records, all of family fam."""
    ok = True
    base = sets[0]
    for path, other in zip(argv[1:], sets[1:]):
        missing = sorted(k for k in base if k not in other)
        added = sorted(k for k in other if k not in base)
        changed = sorted(k for k in other if k in base and base[k] != other[k])
        wrongfam = [k for k in missing if family_of(k[1]) != fam]
        per = {}
        for k in missing:
            per[k[1]] = per.get(k[1], 0) + 1
        good = len(missing) >= nmin and not added and not changed and not wrongfam
        ok = ok and good
        print("expect-missing %s: misses %d of the %d records of %s (%s), adds %d, changes %d, %d missing outside "
              "family %s: %s" % (path, len(missing), len(base), argv[0],
                                 ", ".join("%s %d" % kv for kv in sorted(per.items(), key=lambda kv: -kv[1])) or "none",
                                 len(added), len(changed), len(wrongfam), fam,
                                 "the red arm FIRES as it must" if good else "NOT as expected"))
        for k in missing[:10]:
            print("  missing (%d, %s, %d)" % (k[0], k[1], base[k][0]))
        for k in (added + changed + wrongfam)[:10]:
            print("  unexpected (%d, %s)" % k)
    return ok


def main():
    argv = sys.argv[1:]
    opts = {}
    for name in ("--lo", "--hi", "--journal", "--rows-json", "--restrict", "--min-missing", "--missing-family"):
        if name in argv:
            i = argv.index(name)
            opts[name] = argv[i + 1]
            del argv[i:i + 2]
    exp_missing = "--expect-missing" in argv
    if exp_missing:
        argv.remove("--expect-missing")
    if not argv or any(a.startswith("--") for a in argv) or (exp_missing and len(argv) < 2) or \
            ("--restrict" in opts and len(argv) < 2):
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    table = rows_spec.load_table(opts.get("--rows-json", rows_spec.DEFAULT_JSON))
    lo = parse_num(opts["--lo"]) if "--lo" in opts else None
    hi = parse_num(opts["--hi"]) if "--hi" in opts else None
    ok = True
    sets = []
    for path in argv:
        recs, info = load(path, table, lo, hi)
        if "--restrict" in opts and not sets:
            sel = journal_selection(opts["--restrict"], table)
            n0 = len(recs)
            recs = restrict(recs, sel, table)
            print("restricted %s to the %d rows lines of %s: %d of %d records kept" % (
                path, len(sel), opts["--restrict"], len(recs), n0))
            if not sel:
                ok = False
        sets.append(recs)
        print("%s: %d record lines, %s in range%s%s%s" % (
            path, info["lines"], describe(recs),
            ", %d NEAR_REJECTED_BY_SLOW_PATH" % len(info["rejected"]) if info["rejected"] else "",
            ", %d torn-line markers" % info["repairs"] if info["repairs"] else "",
            ", %d MALFORMED" % len(info["malformed"]) if info["malformed"] else ""))
        for x in info["rejected"][:10]:
            print("  rejected: %s" % x[:160])
        for x in info["malformed"][:10]:
            print("  malformed: %s" % x)
        for x in info["conflicts"][:10]:
            print("  conflicting records: %s" % x)
        if info["malformed"] or info["conflicts"]:
            ok = False
    if exp_missing:
        ok = expect_missing(argv, sets, int(opts.get("--min-missing", "10")), opts.get("--missing-family", "T")) and ok
        print("RESULT: %s. compare_records --expect-missing: %d file(s) against %s (%s)." % (
            "PASS" if ok else "FAIL", len(argv) - 1, argv[0], describe(sets[0])))
        sys.exit(0 if ok else 1)
    base = sets[0]
    for path, other in zip(argv[1:], sets[1:]):
        only_a = sorted(k for k in base if k not in other)
        only_b = sorted(k for k in other if k not in base)
        valdiff = sorted(k for k in base if k in other and base[k] != other[k])
        if only_a or only_b or valdiff:
            ok = False
            print("records differ: %s against %s: %d only in the first, %d only in the second, %d with another "
                  "(v, L, exact)" % (argv[0], path, len(only_a), len(only_b), len(valdiff)))
            for k in only_a[:10]:
                print("  only in %s: (%d, %s, %d)" % (argv[0], k[0], k[1], base[k][0]))
            for k in only_b[:10]:
                print("  only in %s: (%d, %s, %d)" % (path, k[0], k[1], other[k][0]))
            for k in valdiff[:10]:
                print("  (%d, %s): %s against %s" % (k[0], k[1], base[k], other[k]))
        else:
            print("identical: %s and %s (%d records)" % (argv[0], path, len(base)))
    if "--journal" in opts:
        nl, fails = check_journal(opts["--journal"], base, table)
        for x in fails[:20]:
            print(x)
        if fails or nl == 0:
            ok = False
        print("journal %s: %d rows lines, %d disagree with the records file" % (opts["--journal"], nl, len(fails)))
    rng = "" if lo is None and hi is None else " in [%s, %s)" % (lo if lo is not None else 0,
                                                                 hi if hi is not None else "inf")
    print("RESULT: %s. compare_records: %d file(s)%s, first: %s%s." % (
        "PASS" if ok else "FAIL", len(argv), rng, describe(base),
        "" if "--journal" not in opts else ", journal counts and checksums checked"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

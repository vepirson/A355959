#!/usr/bin/env python3
"""Gate R5 of the rows add-on (PLAN_ROWS_V2 section 8): the family part of two runs is byte-identical.

Usage:
  python3 compare_family_lines.py A B [--strip-rows]
      journals: line by line, after masking the values of "wall_s", "t_start", "t_end", "run" and "build" (and, with
      --strip-rows, removing the rows keys "rows", "rreq", "rsel", "rn", "rnw", "rnr", "rns", "rnt", "rnx", "rcs",
      "rxp", "rbad", "rows_mismatch" from every line of both files), the lines must be byte-identical, same count,
      same order. Without --strip-rows a rows key in either file is a difference.
  python3 compare_family_lines.py --hits A B
      hits files: line by line after masking "run=", "build=" and the slow-check time "t=" (the time of the re-check
      differs between runs), byte-identical, same count, same order.
Prints the first differences (up to 5) and one RESULT line, exit 0 iff identical.
Standard library only.
Verification discipline: exact byte comparison after masking only the named run-dependent fields, nothing else.
"""
import re
import sys

ROWS_KEYS = ("rows", "rreq", "rsel", "rn", "rnw", "rnr", "rns", "rnt", "rnx", "rcs", "rxp", "rbad", "rows_mismatch")
MASK_J = [(re.compile(r'"wall_s":[0-9]+(\.[0-9]+)?'), '"wall_s":X'),
          (re.compile(r'"t_start":"[^"]*"'), '"t_start":"X"'),
          (re.compile(r'"t_end":"[^"]*"'), '"t_end":"X"'),
          (re.compile(r'"run":"[^"]*"'), '"run":"X"'),
          (re.compile(r'"build":"[^"]*"'), '"build":"X"')]
STRIP = re.compile(r',"(%s)":("[^"]*"|[0-9]+)' % "|".join(ROWS_KEYS))
MASK_H = [(re.compile(r' run=\S+'), ' run=X'), (re.compile(r' build=\S+'), ' build=X'), (re.compile(r' t=\S+'), ' t=X')]


def read_lines(path):
    with open(path, "rb") as f:
        data = f.read()
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        print("not ASCII: %s" % path)
        return None
    return text.split("\n")


def norm(lines, masks, strip):
    out = []
    for s in lines:
        for rx, rep in masks:
            s = rx.sub(rep, s)
        if strip:
            s = STRIP.sub("", s)
        out.append(s)
    return out


def main():
    argv = sys.argv[1:]
    hits = "--hits" in argv
    strip = "--strip-rows" in argv
    argv = [a for a in argv if a not in ("--hits", "--strip-rows")]
    if len(argv) != 2 or (hits and strip):
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    A, B = argv
    la, lb = read_lines(A), read_lines(B)
    if la is None or lb is None:
        print("RESULT: FAIL. compare_family_lines: unreadable input.")
        sys.exit(1)
    masks = MASK_H if hits else MASK_J
    na, nb = norm(la, masks, strip), norm(lb, masks, strip)
    diffs = [i for i in range(min(len(na), len(nb))) if na[i] != nb[i]]
    ok = not diffs and len(na) == len(nb)
    if not hits and not strip:
        rows_in = [p for p, L in ((A, la), (B, lb)) if any('"rows":' in s for s in L)]
        for p in rows_in:
            print("rows keys present in %s (use --strip-rows to compare the family part)" % p)
    for i in diffs[:5]:
        print("line %d differs:\n  %s\n  %s" % (i + 1, na[i][:300], nb[i][:300]))
    if len(na) != len(nb):
        print("line counts differ: %s %d, %s %d" % (A, len(na) - (na[-1] == ""), B, len(nb) - (nb[-1] == "")))
    nlines = len(na) - (1 if na and na[-1] == "" else 0)
    print("RESULT: %s. compare_family_lines%s%s: %s and %s, %d lines, %d differ after masking %s." % (
        "PASS" if ok else "FAIL", " --hits" if hits else "", " --strip-rows" if strip else "", A, B, nlines,
        len(diffs) + abs(len(na) - len(nb)),
        "run, build, t" if hits else "wall_s, t_start, t_end, run, build" + (" and removing the rows keys" if strip else "")))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

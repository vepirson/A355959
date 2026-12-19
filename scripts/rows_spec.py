#!/usr/bin/env python3
"""Row selection language of the rows add-on (R-CONF, PLAN_ROWS_V2 section 5.2): an independent Python parser.

Grammar (atoms from rows/rows.json):
  SPEC  := "off" | TERM { "," TERM }
  TERM  := ATOM | "-" ATOM            left to right from the empty set: ATOM adds its entries, -ATOM removes them
  ATOM  := "all" | "W" | "R" | "S" | "T" | "b" BASES | LABEL
  BASES := a non-empty strictly increasing subsequence of "2357"
  LABEL := the exact label of an entry (W2, R3/2, S3-2-1, P10, T8, ...)
Rules: a SPEC whose first TERM is a removal is a usage error, no spaces, exact case-sensitive matching, an unknown
atom is "unknown row atom X". rreq = the result, rsel = rreq AND supported(bases), where supported(bases) = the
entries whose support lies inside the --bases mask. Usage errors: a LABEL in a positive TERM whose support is not
inside --bases ("W3 needs base 3, which --bases 2 turns off"), an empty rsel. Families, "all" and base atoms are
reduced silently and reported (auto_deselected).

The support of every entry is re-derived here from its "def" (own factorization), never read from "supp", and the
atoms of rows.json must equal this script's own derivation (else exit 1).

Usage:
  python3 rows_spec.py SPEC [--bases B] [--rows-json PATH]
      prints "rreq=<hex> rsel=<hex> n_req=<n> n_sel=<n> auto_deselected=<labels>" (masks: 217-bit sets, bit e =
      entry e, 55 lowercase hex digits, most significant first; labels comma separated, "none" when empty), exit 0;
      a usage error prints "rows_spec: <message>" on stderr, exit 2. SPEC "off" prints "rows=off".
  python3 rows_spec.py --selftest     fixed specs with their expected counts, exit 1 on any difference.
Importable: load_table(path), parse_spec(spec, bases_mask, table) -> (rreq, rsel, auto) as sets of ids, or raises
SpecError, mask_hex(set).
Standard library only.
Verification discipline: independent of the C++ parser of fqgpu (gate R9 compares both), supports re-derived from
the definitions.
"""
import json
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DEFAULT_JSON = os.path.join(ROOT, "rows", "rows.json")
BASES = (2, 3, 5, 7)


class SpecError(Exception):
    pass


def factor_small(n):
    """{prime: exponent} of n >= 1 by trial division."""
    out = {}
    q = 2
    while q * q <= n:
        while n % q == 0:
            out[q] = out.get(q, 0) + 1
            n //= q
        q += 1
    if n > 1:
        out[n] = out.get(n, 0) + 1
    return out


def coeffs_of_def(d):
    """The coefficient vector on (q2, q3, q5, q7) of an entry, re-derived from its definition."""
    def ev(a):
        f = factor_small(a)
        if any(q not in BASES for q in f):
            raise ValueError("not 7-smooth: %d" % a)
        return [f.get(b, 0) for b in BASES]
    t = d["type"]
    if t == "W":
        return ev(d["a"])
    if t == "T":
        return [d["a"] * x for x in ev(d["a"])]
    if t == "R":
        return [x - y for x, y in zip(ev(d["num"]), ev(d["den"]))]
    if t == "S":
        out = [0, 0, 0, 0]
        for j, c in d["lambda"].items():
            j = int(j)
            out = [o + c * j * x for o, x in zip(out, ev(j))]
        return out
    raise ValueError("unknown type %s" % t)


class Table:
    def __init__(self, path=DEFAULT_JSON):
        with open(path, "rb") as f:
            raw = f.read()
        obj = json.loads(raw.decode("ascii"))
        self.path = path
        self.raw = raw
        self.obj = obj
        self.n = len(obj["entries"])
        self.labels = [x["label"] for x in obj["entries"]]
        self.index = {lab: i for i, lab in enumerate(self.labels)}
        self.family = [x["def"]["type"] for x in obj["entries"]]
        self.coeffs = [coeffs_of_def(x["def"]) for x in obj["entries"]]
        self.supp = [frozenset(b for b, c in zip(BASES, d) if c) for d in self.coeffs]
        for i, x in enumerate(obj["entries"]):
            if x["id"] != i:
                raise ValueError("entry %d has id %s" % (i, x["id"]))
        self.atoms = {"all": set(range(self.n))}
        for f in "WRST":
            self.atoms[f] = {i for i in range(self.n) if self.family[i] == f}
        for bs in all_base_sets():
            self.atoms["b" + bs] = {i for i in range(self.n) if self.supp[i] <= set(int(c) for c in bs)}
        theirs = {k: set(v) for k, v in obj["atoms"].items()}
        if theirs != self.atoms:
            raise ValueError("the atoms of %s differ from their derivation from the definitions" % path)
        derived_supp = ["".join(str(b) for b in BASES if b in s) for s in self.supp]
        if derived_supp != [x["supp"] for x in obj["entries"]] or \
                [list(d) for d in self.coeffs] != [x["d"] for x in obj["entries"]]:
            raise ValueError("supp or d of %s differ from their derivation from the definitions" % path)


def all_base_sets():
    out = []
    for m in range(1, 16):
        out.append("".join(str(b) for k, b in enumerate(BASES) if (m >> k) & 1))
    return out


def parse_bases(s):
    """Non-empty strictly increasing subsequence of 2357 -> set of ints, else None."""
    if not s:
        return None
    pos = 0
    out = []
    for c in s:
        k = "2357".find(c, pos)
        if k < 0:
            return None
        out.append(int(c))
        pos = k + 1
    return set(out)


def load_table(path=DEFAULT_JSON):
    return Table(path)


def parse_spec(spec, bases, table):
    """spec string, bases as a set of ints -> (rreq, rsel, auto_deselected) sets of entry ids."""
    if spec == "off":
        return set(), set(), set()
    if not spec or any(c.isspace() for c in spec):
        raise SpecError("--rows SPEC must be non-empty and without spaces")
    cur = set()
    for k, term in enumerate(spec.split(",")):
        neg = term.startswith("-")
        atom = term[1:] if neg else term
        if not atom:
            raise SpecError("empty term in --rows %s" % spec)
        if k == 0 and neg:
            raise SpecError("--rows %s starts with a removal (start from an atom, for example all,%s)" % (spec, term))
        if atom in table.atoms:
            ids = table.atoms[atom]
        elif atom in table.index:
            i = table.index[atom]
            ids = {i}
            if not neg and not table.supp[i] <= bases:
                miss = sorted(table.supp[i] - bases)
                raise SpecError("%s needs base%s %s, which --bases %s turns off" % (
                    atom, "s" if len(miss) > 1 else "", ", ".join(str(b) for b in miss),
                    "".join(str(b) for b in sorted(bases))))
        else:
            raise SpecError("unknown row atom %s" % atom)
        cur = cur - ids if neg else cur | ids
    supported = {i for i in range(table.n) if table.supp[i] <= bases}
    rsel = cur & supported
    if not rsel:
        raise SpecError("--rows selects no entry that --bases can compute")
    return cur, rsel, cur - rsel


def mask_hex(ids):
    v = 0
    for i in ids:
        v |= 1 << i
    return "%055x" % v


def describe(rreq, rsel, auto, table):
    labels = ",".join(table.labels[i] for i in sorted(auto)) or "none"
    return "rreq=%s rsel=%s n_req=%d n_sel=%d auto_deselected=%s" % (mask_hex(rreq), mask_hex(rsel), len(rreq),
                                                                     len(rsel), labels)


SELFTEST = [  # spec, bases, expected (n_req, n_sel) or the start of the error message
    ("all", "2357", (217, 217)), ("W", "2357", (140, 140)), ("b2", "2357", (15, 15)), ("b23", "2357", (64, 64)),
    ("all,-T", "2357", (172, 172)), ("W,-W4,-W8", "2357", (138, 138)), ("W2,R3/2,T8,P10", "2357", (4, 4)),
    ("-T", "2357", "--rows -T starts with a removal"), ("W3", "2", "W3 needs base 3, which --bases 2 turns off"),
    ("b35", "2357", (27, 27)), ("W", "7", (140, 3)), ("all", "2", (217, 15)), ("Q7", "2357", "unknown row atom Q7"),
    ("P", "2357", "unknown row atom P"), ("all,-S3-2-1", "2357", (216, 216)), ("R", "2", "--rows selects no entry"),
    ("W,,R", "2357", "empty term"), ("R5/4", "23", "R5/4 needs base 5, which --bases 23 turns off"),
    ("R7/6", "2", "R7/6 needs bases 3, 7, which --bases 2 turns off"), ("b2357", "2357", (217, 217)),
    ("all,-b2", "2357", (202, 202)), ("T", "2357", (45, 45)), ("S", "2357", (10, 10)), ("R", "2357", (22, 22)),
]


def selftest(table):
    bad = 0
    for spec, bs, want in SELFTEST:
        try:
            rreq, rsel, auto = parse_spec(spec, parse_bases(bs), table)
            got = (len(rreq), len(rsel))
        except SpecError as e:
            got = str(e)
        ok = got == want if isinstance(want, tuple) else isinstance(got, str) and got.startswith(want)
        print("%s  --rows %-20s --bases %-4s -> %s" % ("ok  " if ok else "FAIL", spec, bs, got))
        bad += 0 if ok else 1
    # masks of the 15 base atoms equal the supported sets of the 15 masks
    for bs in all_base_sets():
        rreq, rsel, auto = parse_spec("all", parse_bases(bs), table)
        if rsel != table.atoms["b" + bs]:
            print("FAIL  --rows all --bases %s: rsel differs from atom b%s" % (bs, bs))
            bad += 1
    print("RESULT: %s. rows_spec selftest: %d of %d specs as expected, the 15 base atoms equal the supported sets"
          % ("PASS" if bad == 0 else "FAIL", len(SELFTEST) - min(bad, len(SELFTEST)), len(SELFTEST)))
    return 0 if bad == 0 else 1


def main():
    argv = sys.argv[1:]
    path = DEFAULT_JSON
    if "--rows-json" in argv:
        i = argv.index("--rows-json")
        path = argv[i + 1]
        del argv[i:i + 2]
    try:
        table = load_table(path)
    except ValueError as e:
        print("rows_spec: %s" % e, file=sys.stderr)
        sys.exit(1)
    if "--selftest" in argv:
        sys.exit(selftest(table))
    bases = "2357"
    if "--bases" in argv:
        i = argv.index("--bases")
        bases = argv[i + 1]
        del argv[i:i + 2]
    if len(argv) != 1:
        print("usage: rows_spec.py SPEC [--bases B] [--rows-json PATH] | --selftest", file=sys.stderr)
        sys.exit(2)
    bset = parse_bases(bases)
    if bset is None:
        print("rows_spec: --bases must be a non-empty subsequence of 2357", file=sys.stderr)
        sys.exit(2)
    if argv[0] == "off":
        print("rows=off")
        return
    try:
        rreq, rsel, auto = parse_spec(argv[0], bset, table)
    except SpecError as e:
        print("rows_spec: %s" % e, file=sys.stderr)
        sys.exit(2)
    print(describe(rreq, rsel, auto, table))


if __name__ == "__main__":
    main()

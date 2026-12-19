#!/usr/bin/env python3
"""Independent checker for fqgpu and fqfamily journals (primes p with (p+k)^(p-1) == 1 (mod p^2), k = 2..10), and
for the records of the rows add-on of fqgpu (near-Wieferich records of 217 linear forms in the Fermat quotients).

A copy of scripts/check_journal.py of vepirson/A355963 (the checker of the CPU runs), extended 2026-12-10 for fqgpu:
the key "bases" (the power chains a line computed, "2357" when absent as in the fqfamily journals), coverage read
per k, several journals at once (one per GPU), and recomputation by Miller-Rabin for narrow lines near 2^60.
Extended 2026-12-12 for the rows add-on (items R1 to R9 below). Standard library only, no code in common with the
programs (the selection grammar comes from scripts/rows_spec.py, itself independent of the C++ parser). It checks:

  1. Every journal line is well formed (JSON object, each key once, the required keys with the right types,
     n<k> equal to the length of h<k>, status "done", fault 0, slow_mismatch 0, target "p+k", k from 2 to 10,
     "bases" a non-empty subsequence of "2357", rs<b> = 0 for a base that is off, n<k> = 0 and h<k> = [] for a k
     whose bases are not all on). A line written by a run with a planted fault (fault = 1) is refused unless
     --accept-fault-lines is given (positive controls only). A malformed line never counts as coverage.
  2. Per k = 2..10, the lines that cover k (k's bases are on) tile [LO, HI) with no gap and no overlap (lines with
     the same interval must agree in the prime count and in every checksum and hit both computed, and are then
     counted once). The k whose coverage is required are --ks (default: every k with at least one line).
  3. Per k, the prime counts add up to pi(10^n) - pi(LO) at every line end 10^n, the end HI included (OEIS
     A006880), when LO is 0 or a power of ten. For another LO no pi check is possible and the report says so.
  4. Every reported hit is re-checked from the definition: p is prime (deterministic Miller-Rabin, a proof below
     3.3 * 10^24) and (p + k)^(p - 1) == 1 (mod p^2).
  5. With --hits FILE [FILE ...]: the hits files have exactly the journal's hits (one "HIT k=K p=P ... slowcheck=ok"
     line each, no "HIT_REJECTED_BY_SLOW_PATH" line).
  6. With --recompute A [A ...] and --recompute-sample N [--seed S]: each line starting at A is recomputed from
     scratch (segmented sieve of Eratosthenes, b^p mod p^2 by Python's pow for the bases on, the M61 checksums,
     the hits by k^p == k + p (mod p^2) for p > 7 and by the definition for p <= 7). Prime count, checksums and
     hits must be identical to every line on that interval. --recompute-mr A: the same with the primes found by
     deterministic Miller-Rabin on every odd number (for narrow lines where the sieve's base primes up to
     sqrt(b) are too many for Python, such as near 2^60). --jobs N splits the work over N processes.
  7. With --brute FILE (the output of brute_force.py N): for every required k, the journal's hits below N are
     exactly the brute force's.
  8. With --b18 FILE: the journal of the separate k = 2 program fqsearch, as in the original checker.

Rows add-on (fqgpu --rows SPEC, rows/rows.json, the records file). A rows line carries the keys rows (the table
id), rreq and rsel (217-bit entry masks, 55 lowercase hex digits), rn, rnw, rnr, rns, rnt (records per family W,
R, S, T), rnx (exact values), rcs (M61 checksum of the line's records), rxp, rbad and rows_mismatch. A rows line
is ACCEPTED (rows coverage) when item 1 accepts it, its rows id is the id of rows.json, and rbad = rows_mismatch = 0.
  R1. rows.json (when rows are checked): the id is the first 16 hex digits of the sha256 of the file; every entry's
      label, family, kind, L, pfull = 2L + 1, exact set ({0} for kinds q and s, {-1, +1} for kind t), e, d and
      support are re-derived from its "def" by this script's own factorization; ids in order, labels unique,
      counts W 140, R 22, S 10, T 45; record_rule "R5f"; every selection atom's entry list equals its derivation.
  R2. Line grammar: the rows keys are optional, all of them when "rows" is present, rreq and rsel 55 lowercase hex
      digits below 2^217, rsel == rreq AND supported(bases of the line) ("rsel is not rreq AND supported(bases)"),
      rn = rnw + rnr + rns + rnt, rnx <= rn, rcs < 2^61 - 1. A line of another row table is family-only (warning).
  R3. Accepted rows lines on the same interval with the same rows id and rsel agree in rn .. rcs (never rxp).
  R4. With --records FILE ...: every line parses strictly ("NEAR p=.. row=.. L=.. v=.. exact=0|1 run=.. ok"); a
      malformed line fails unless the next line is a REPAIR_TORN_LINE marker, NEAR_REJECTED_BY_SLOW_PATH lines
      fail. Each record: label known, L the entry's, |v| <= L, |v| <= (p-1)/2, p >= 11, p prime (Miller-Rabin),
      exact flag == (v in the exact set), rule R5f (p <= pfull implies v exact), and the value by the definition
      with Python's pow: W a: a^(p-1) == 1 + p v, R n/d: n^(p-1) == d^(p-1) (1 + p v), T a: a^p == a + p v, sums:
      sum l_j j^p - sum l_j j == p v (all mod p^2). A record is identified by (p, label, v), the run id is
      provenance only; two records with the same (p, label) and different v fail ("conflicting records").
  R5. For every accepted rows line [a, b): the records with a <= p < b whose entry is in its rsel match its rn,
      rnw .. rnx and rcs (rcs = sum of (p mod M61) * (((id + 1) << 32) | (v mod 2^32)) mod M61), else "records
      file and journal disagree for [a, b)". A record that no accepted rows line claims is an orphan: a warning,
      never coverage, never a failure (a record that fails R4 fails whether claimed or not).
  R6. For every accepted rows line and every k = 2..10 with T<k> in its rsel: {p in h<k> : p >= 11} equals
      {p : (p, T<k>, +1) is a record of the line} (M5(b) with mu = +1).
  R7. --rows-require SPEC (or --rows = all): the accepted rows lines whose rsel holds the entry tile [LO, HI) for
      every entry of SPEC (gaps and overlaps fail as for k, identical intervals counted once); one report line per
      family, the first gap of each incomplete entry. Without --rows-require rows lines are validated only.
  R8. --recompute / --recompute-mr A on an accepted rows line also recomputes its records: q_b = b^-1 t_b (mod p)
      from the recomputed residues b^p = b + p t_b (mod p^2), v = sum d_i q_i (mod p), rule R5f, compared exactly
      with the line's records ("rows recompute differs for [a, b)").
  R9. --brute-rows FILE (the output of brute_rows.py N): for every entry whose rows coverage includes
      [LO, min(HI, N)), its records there equal the brute force's ("records differ from the brute force").

Usage:
  python3 check_journal.py --journal FILE[.gz] [FILE ...] [--hits FILE ...] [--lo 0] [--hi 1e14] [--ks 2,4,8]
                           [--brute FILE] [--recompute A ...] [--recompute-mr A ...] [--jobs N] [--allow-partial]
                           [--records FILE ...] [--rows-require SPEC | --rows] [--rows-json PATH]
                           [--brute-rows FILE]

Prints a report and ends with one RESULT line. Exit code 0 when every check passes, 1 otherwise.
Verification discipline: exact integer arithmetic only, every number re-derived from the definition or from
published values of pi(10^n); the rows table re-derived from its definitions, every record re-checked by the
definition with Python's pow.
"""
import argparse
import bisect
import gzip
import hashlib
import json
import math
import os
import re
import sys
import random
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rows_spec  # noqa: E402  (the selection grammar, independent of the C++ parser)

M61 = (1 << 61) - 1
BASES = (2, 3, 5, 7)
KS = tuple(range(2, 11))
K_BASES = {2: {2}, 3: {3}, 4: {2}, 5: {5}, 6: {2, 3}, 7: {7}, 8: {2}, 9: {3}, 10: {2, 5}}
# pi(10^n), OEIS A006880
PI_POW10 = {10 ** 1: 4, 10 ** 2: 25, 10 ** 3: 168, 10 ** 4: 1229, 10 ** 5: 9592, 10 ** 6: 78498,
            10 ** 7: 664579, 10 ** 8: 5761455, 10 ** 9: 50847534, 10 ** 10: 455052511,
            10 ** 11: 4118054813, 10 ** 12: 37607912018, 10 ** 13: 346065536839,
            10 ** 14: 3204941750802, 10 ** 15: 29844570422669, 10 ** 16: 279238341033925}

INT_KEYS = ["a", "b", "primes", "fault", "slow_mismatch", "kmin", "kmax", "rs2", "rs3", "rs5", "rs7"] + \
           ["n%d" % k for k in KS]
ARR_KEYS = ["h%d" % k for k in KS]
STR_KEYS = ["target", "engine", "status"]
OPTIONAL = {"thread": int, "cpu_s": float, "wall_s": float, "t_start": str, "t_end": str, "build": str,
            "seg_kb": int, "run": str, "bases": str, "device": int}
ROWS_STR_KEYS = ("rows", "rreq", "rsel")
ROWS_INT_KEYS = ("rn", "rnw", "rnr", "rns", "rnt", "rnx", "rcs", "rxp", "rbad", "rows_mismatch")
ROWS_COUNT_KEYS = ("rn", "rnw", "rnr", "rns", "rnt", "rnx", "rcs")
HEX55 = re.compile(r"^[0-9a-f]{55}$")
ROWS = None  # the RowsTable, loaded before the journals are read


def parse_num(s):
    """'123', '1e14', '2^60' -> int (exact)."""
    s = s.strip()
    if "^" in s:
        b, e = s.split("^")
        return int(b) ** int(e)
    if "e" in s.lower():
        m, e = s.lower().split("e")
        return int(m) * 10 ** int(e)
    return int(s)


def open_text(path):
    return gzip.open(path, "rt", encoding="ascii") if path.endswith(".gz") else open(path, "r", encoding="ascii")


def is_prime(n):
    """Deterministic Miller-Rabin with the first 13 primes as bases: a proof for n < 3.3 * 10^24."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
    for q in small:
        if n % q == 0:
            return n == q
    if n >= 3317044064679887385961981:
        raise ValueError("is_prime: n too large for the deterministic base set")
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


def is_hit_definition(p, k):
    return pow(p + k, p - 1, p * p) == 1


def bases_of(d):
    return {int(c) for c in d["bases"]}


def covers(d, k):
    return K_BASES[k] <= bases_of(d)


# ------------------------------------------------------------------------------------------- rows table (item R1)
def exps7(a):
    """(e2, e3, e5, e7) of a 7-smooth a >= 1, None if a is not 7-smooth (own factorization)."""
    out = []
    for q in BASES:
        e = 0
        while a % q == 0:
            a //= q
            e += 1
        out.append(e)
    return out if a == 1 else None


class RowsTable:
    """rows/rows.json with every entry re-derived from its definition (item R1). problems = the differences."""

    def __init__(self, path):
        with open(path, "rb") as f:
            raw = f.read()
        self.path = path
        self.id = hashlib.sha256(raw).hexdigest()[:16]
        obj = json.loads(raw.decode("ascii"))
        ents = obj.get("entries", [])
        self.n = len(ents)
        self.problems = []
        bad = self.problems.append
        self.label, self.fam, self.L, self.pfull, self.exact, self.defn, self.d, self.supp = [], [], [], [], [], [], [], []
        for i, x in enumerate(ents):
            dfn = x.get("def", {})
            t = dfn.get("type")
            if x.get("id") != i:
                bad("entry %d has id %s" % (i, x.get("id")))
            if t in ("W", "T"):
                a = dfn["a"]
                e = exps7(a)
                if e is None or not 2 <= a <= (1000 if t == "W" else 100):
                    bad("entry %d: %s%d is not a 7-smooth base in range" % (i, t, a))
                    e = [0, 0, 0, 0]
                lab = "%s%d" % (t, a)
                d = list(e) if t == "W" else [a * c for c in e]
                kind, ee = ("q" if t == "W" else "t"), list(e)
                L = 65536 if t == "W" and a in (3, 5, 7) else 1000
                dd = ("W", a) if t == "W" else ("T", a)
            elif t == "R":
                num, den = dfn["num"], dfn["den"]
                en, ed = exps7(num), exps7(den)
                if en is None or ed is None or num != den + 1 or den < 2:
                    bad("entry %d: R%d/%d is not a consecutive 7-smooth pair" % (i, num, den))
                    en, ed = [0, 0, 0, 0], [0, 0, 0, 0]
                lab = "R%d/%d" % (num, den)
                d = [u - w for u, w in zip(en, ed)]
                kind, ee, L, dd = "q", list(d), 1000, ("R", num, den)
            elif t == "S":
                lam = {int(j): c for j, c in dfn["lambda"].items()}
                d = [0, 0, 0, 0]
                for j, c in lam.items():
                    ej = exps7(j)
                    if ej is None or not 1 <= j <= 10:
                        bad("entry %d: sum term %d out of range" % (i, j))
                        continue
                    d = [u + c * j * w for u, w in zip(d, ej)]
                pos = sorted((j for j, c in lam.items() if c == 1), reverse=True)
                neg = sorted((j for j, c in lam.items() if c == -1), reverse=True)
                if len(pos) + len(neg) != len(lam):
                    bad("entry %d: sum coefficients other than +-1" % i)
                if not neg and pos == list(range(len(pos), 0, -1)):
                    lab = "P%d" % len(pos)
                else:
                    lab = "S" + "-".join(str(j) for j in pos + neg)
                kind, ee, L, dd = "s", None, 1000, ("S", tuple(sorted(lam.items())))
            else:
                bad("entry %d: unknown definition %s" % (i, dfn))
                lab, d, kind, ee, L, dd = "?%d" % i, [0, 0, 0, 0], "?", None, 0, ("?",)
            fam = "S" if t == "S" else t
            supp = frozenset(b for b, c in zip(BASES, d) if c)
            exact = [-1, 1] if kind == "t" else [0]
            checks = [("label", lab), ("family", fam), ("kind", kind), ("L", L), ("pfull", 2 * L + 1),
                      ("exact", exact), ("d", d), ("e", ee), ("supp", "".join(str(b) for b in BASES if b in supp))]
            for key, want in checks:
                if x.get(key) != want:
                    bad("entry %d (%s): %s is %r, derived %r" % (i, lab, key, x.get(key), want))
            if not supp:
                bad("entry %d (%s): empty support" % (i, lab))
            self.label.append(lab)
            self.fam.append(fam)
            self.L.append(L)
            self.pfull.append(2 * L + 1)
            self.exact.append(tuple(exact))
            self.defn.append(dd)
            self.d.append(tuple(d))
            self.supp.append(supp)
        self.index = {lab: i for i, lab in enumerate(self.label)}
        if len(self.index) != self.n:
            bad("labels are not unique")
        cnt = {f: self.fam.count(f) for f in "WRST"}
        if cnt != {"W": 140, "R": 22, "S": 10, "T": 45} or self.n != 217:
            bad("family counts %s, total %d (plan: W 140, R 22, S 10, T 45, 217)" % (cnt, self.n))
        if self.fam != sorted(self.fam, key="WRST".index):
            bad("families are not in the order W, R, S, T")
        allw = [a for a in range(2, 1001) if exps7(a) is not None]
        allt = [a for a in range(2, 101) if exps7(a) is not None]
        if [x[1] for x in self.defn if x[0] == "W"] != allw or [x[1] for x in self.defn if x[0] == "T"] != allt:
            bad("the W entries are not every 7-smooth a in [2, 1000] ascending, or the T entries every one in [2, 100]")
        if obj.get("record_rule") != "R5f":
            bad("record_rule is %r, not R5f" % obj.get("record_rule"))
        atoms = {"all": set(range(self.n))}
        for f in "WRST":
            atoms[f] = {i for i in range(self.n) if self.fam[i] == f}
        for m in range(1, 16):
            bs = "".join(str(b) for k, b in enumerate(BASES) if (m >> k) & 1)
            on = {int(c) for c in bs}
            atoms["b" + bs] = {i for i in range(self.n) if self.supp[i] <= on}
        theirs = {k: set(v) for k, v in obj.get("atoms", {}).items()}
        if theirs != atoms:
            bad("the atoms of rows.json differ from their derivation (%s)" %
                sorted(k for k in set(atoms) | set(theirs) if atoms.get(k) != theirs.get(k))[:10])
        self.atoms = atoms
        self.supported_mask = {}
        for m in range(1, 16):
            on = {b for k, b in enumerate(BASES) if (m >> k) & 1}
            bs = "".join(str(b) for b in BASES if b in on)
            self.supported_mask[bs] = sum(1 << i for i in range(self.n) if self.supp[i] <= on)
        self.tk = {k: self.index.get("T%d" % k) for k in KS}

    def supported(self, bases):
        return self.supported_mask[bases]


def rows_value_ok(p, dd, s):
    """The definition of 5.4 step 3 with Python's pow: True iff the entry's value at p is s (mod p)."""
    m = p * p
    S = s % p
    t = dd[0]
    if t == "W":
        return pow(dd[1], p - 1, m) == (1 + p * S) % m
    if t == "T":
        return pow(dd[1], p, m) == (dd[1] + p * S) % m
    if t == "R":
        return pow(dd[1], p - 1, m) == pow(dd[2], p - 1, m) * (1 + p * S) % m
    if t == "S":
        tot = sum(c * pow(j, p, m) for j, c in dd[1]) - sum(c * j for j, c in dd[1])
        return (tot - p * S) % m == 0
    return False


def check_record_group(args):
    """Worker: [(p, [(eid, s), ...]), ...] -> list of (p, eid, s, reason) for records that fail the definition or
    whose p is not prime (the cheap per-record checks are done in the main process)."""
    groups, defs = args
    out = []
    for p, items in groups:
        if not is_prime(p):
            for eid, s in items:
                out.append((p, eid, s, "p is not prime"))
            continue
        for eid, s in items:
            if not rows_value_ok(p, defs[eid], s):
                out.append((p, eid, s, "record fails the definition"))
    return out


# ------------------------------------------------------------------------------------------- journal parsing
def no_dup_hook(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError("duplicate key " + k)
        d[k] = v
    return d


ACCEPT_FAULT = False  # set by --accept-fault-lines (positive controls only)


def parse_rows_keys(d):
    """Item R2. Returns a reason string or None. Sets d["_rows_acc"] for an accepted rows line."""
    present = [k for k in ROWS_STR_KEYS + ROWS_INT_KEYS if k in d]
    d["_rows_acc"] = False
    if not present:
        return None
    if "rows" not in d or len(present) != len(ROWS_STR_KEYS) + len(ROWS_INT_KEYS):
        return "rows keys incomplete (all of %s when rows is present)" % ",".join(ROWS_STR_KEYS + ROWS_INT_KEYS)
    for k in ROWS_STR_KEYS:
        if type(d[k]) is not str:
            return "key %s is not a string" % k
    for k in ROWS_INT_KEYS:
        if type(d[k]) is not int or d[k] < 0 or d[k] >= 1 << 64:
            return "key %s is not an unsigned 64-bit integer" % k
    for k in ("rreq", "rsel"):
        if not HEX55.match(d[k]) or int(d[k], 16) >> 217:
            return "%s is not 55 lowercase hex digits below 2^217" % k
    if d["rn"] != d["rnw"] + d["rnr"] + d["rns"] + d["rnt"]:
        return "rn is not rnw + rnr + rns + rnt"
    if d["rnx"] > d["rn"]:
        return "rnx > rn"
    if d["rcs"] >= M61:
        return "rcs not reduced mod 2^61 - 1"
    if ROWS is None:
        return "a rows line but no rows.json could be read"
    if d["rows"] == ROWS.id:
        if int(d["rsel"], 16) != int(d["rreq"], 16) & ROWS.supported(d["bases"]):
            return "rsel is not rreq AND supported(bases)"
        d["_rows_acc"] = d["rbad"] == 0 and d["rows_mismatch"] == 0
        d["_rsel"] = int(d["rsel"], 16)
    return None


def parse_family_line(s):
    """Returns (dict, None) for a valid line or (None, reason)."""
    s = s.rstrip("\n")
    if not s.startswith("{") or not s.endswith("}"):
        return None, "not a complete JSON object (torn or glued line)"
    try:
        d = json.loads(s, object_pairs_hook=no_dup_hook)
    except ValueError as e:
        return None, "JSON: %s" % e
    for k in INT_KEYS:
        v = d.get(k)
        if type(v) is not int or v < 0 or v >= 1 << 64:
            return None, "key %s missing or not an unsigned 64-bit integer" % k
    for k in ARR_KEYS:
        v = d.get(k)
        if type(v) is not list or any(type(x) is not int or x < 0 for x in v):
            return None, "key %s missing or not an array of unsigned integers" % k
    for k in STR_KEYS:
        if type(d.get(k)) is not str:
            return None, "key %s missing or not a string" % k
    for k, v in d.items():
        if k in INT_KEYS or k in ARR_KEYS or k in STR_KEYS or k in ROWS_STR_KEYS or k in ROWS_INT_KEYS:
            continue
        t = OPTIONAL.get(k)
        if t is None:
            return None, "unknown key %s" % k
        if not (type(v) is t or (t is float and type(v) is int)):
            return None, "key %s has the wrong type" % k
    b = d.setdefault("bases", "2357")
    if not b or any(c not in "2357" for c in b) or list(b) != sorted(set(b), key="2357".index):
        return None, "bases %r is not a non-empty subsequence of 2357" % b
    for k in KS:
        if d["n%d" % k] != len(d["h%d" % k]):
            return None, "n%d differs from the length of h%d" % (k, k)
    if not d["a"] < d["b"]:
        return None, "a >= b"
    if d["target"] != "p+k" or d["kmin"] != 2 or d["kmax"] != 10:
        return None, "not a family line (target p+k, k = 2..10)"
    if d["status"] != "done" or (d["fault"] != 0 and not ACCEPT_FAULT) or d["slow_mismatch"] != 0:
        return None, "status %s, fault %d, slow_mismatch %d" % (d["status"], d["fault"], d["slow_mismatch"])
    on = bases_of(d)
    for bb in BASES:
        if bb not in on and d["rs%d" % bb] != 0:
            return None, "rs%d of a base that is off is not 0" % bb
    for k in KS:
        if not K_BASES[k] <= on and d["n%d" % k] != 0:
            return None, "hits for k = %d whose bases are off" % k
        for p in d["h%d" % k]:
            if not d["a"] <= p < d["b"]:
                return None, "hit %d for k = %d outside the line's interval" % (p, k)
    for k in ("rs2", "rs3", "rs5", "rs7"):
        if d[k] >= M61:
            return None, "%s not reduced mod 2^61 - 1" % k
    why = parse_rows_keys(d)
    if why:
        return None, why
    return d, None


def parse_b18_line(s):
    s = s.rstrip("\n")
    if not s.startswith("{") or not s.endswith("}"):
        return None, "not a complete JSON object"
    try:
        d = json.loads(s, object_pairs_hook=no_dup_hook)
    except ValueError as e:
        return None, "JSON: %s" % e
    for k in ("a", "b", "primes", "rsum", "slow_mismatch", "k", "fault"):
        if type(d.get(k)) is not int or d[k] < 0:
            return None, "key %s missing or not an unsigned integer" % k
    if type(d.get("hits")) is not list or any(type(x) is not int for x in d["hits"]):
        return None, "key hits missing or not an array of integers"
    if d.get("target") != "p+2" or d["k"] != 2 or d.get("status") != "done" or d["fault"] or d["slow_mismatch"]:
        return None, "not a clean k = 2 line"
    if not d["a"] < d["b"]:
        return None, "a >= b"
    return d, None


def read_journal(path, parser):
    lines, bad = [], []
    with open_text(path) as f:
        for i, s in enumerate(f, 1):
            if not s.strip():
                continue
            d, why = parser(s)
            if d is None:
                bad.append((i, why))
            else:
                lines.append(d)
    return lines, bad


def dedupe_and_tile(lines, lo, hi, fields_of):
    """Removes duplicate intervals (they must agree in fields_of(d1, d2)), then checks the tiling of [lo, hi).
    Returns (unique lines inside [lo, hi), conflicts, gaps, overlaps, outside, covered_prefix_end)."""
    by_iv, conflicts = {}, []
    for d in lines:
        key = (d["a"], d["b"])
        if key in by_iv:
            if any(by_iv[key][f] != d[f] for f in fields_of(by_iv[key], d)):
                conflicts.append(key)
        else:
            by_iv[key] = d
    inside = [d for key, d in sorted(by_iv.items()) if lo <= key[0] and key[1] <= hi]
    outside = [key for key in by_iv if not (lo <= key[0] and key[1] <= hi)]
    gaps, overlaps = [], []
    pos = lo
    prefix_end = None
    for d in inside:
        if d["a"] > pos:
            gaps.append((pos, d["a"]))
            if prefix_end is None:
                prefix_end = pos
        elif d["a"] < pos:
            overlaps.append((d["a"], min(pos, d["b"])))
        pos = max(pos, d["b"])
    if pos < hi:
        gaps.append((pos, hi))
        if prefix_end is None:
            prefix_end = pos
    if prefix_end is None:
        prefix_end = hi
    return inside, conflicts, gaps, overlaps, outside, prefix_end


def common_fields(d1, d2):
    """Fields two lines on the same interval must agree in: the prime count, the checksums of the bases on in both,
    the hits of the k covered by both."""
    on = bases_of(d1) & bases_of(d2)
    return ["primes"] + ["rs%d" % b for b in BASES if b in on] + ["h%d" % k for k in KS if K_BASES[k] <= on]


# ------------------------------------------------------------------------------------------- records (item R4)
REC_RE = re.compile(r"^NEAR p=(0|[1-9][0-9]*) row=([A-Za-z0-9/\-]+) L=(0|[1-9][0-9]*) v=(0|-?[1-9][0-9]*) "
                    r"exact=([01]) run=(\S+) ok$")


def read_records(paths, fails):
    """-> (dict (p, eid) -> v, number of lines, list of per-record problems (p, eid, v, reason)).
    Malformed lines, rejected lines and conflicts are appended to fails."""
    recs = {}
    nlines, nrep, rejected, malformed, conflicts, unknown = 0, 0, [], [], [], []
    for path in paths:
        with open_text(path) as f:
            text = f.read().split("\n")
        if text and text[-1] == "":
            text.pop()
        for i, s in enumerate(text):
            if s.startswith("REPAIR_TORN_LINE run=") and " t=" in s:
                nrep += 1
                continue
            if s.startswith("NEAR_REJECTED_BY_SLOW_PATH "):
                rejected.append("%s:%d: %s" % (path, i + 1, s[:140]))
                continue
            m = REC_RE.match(s)
            if m is None or m.group(2) not in ROWS.index:
                nxt = text[i + 1] if i + 1 < len(text) else ""
                if nxt.startswith("REPAIR_TORN_LINE run="):
                    continue
                if m is not None:
                    unknown.append("%s:%d: %s" % (path, i + 1, s[:140]))
                else:
                    malformed.append("%s:%d: %s" % (path, i + 1, s[:140]))
                continue
            nlines += 1
            p, eid, L, v = int(m.group(1)), ROWS.index[m.group(2)], int(m.group(3)), int(m.group(4))
            ex = int(m.group(5))
            key = (p, eid)
            if key in recs:
                if recs[key][0] != v:
                    conflicts.append("(%d, %s): v = %d and %d" % (p, m.group(2), recs[key][0], v))
                continue
            recs[key] = (v, L, ex)
    print("records %s: %d record lines, %d distinct records (p, row, v), %d torn-line markers, %d malformed, "
          "%d unknown rows, %d NEAR_REJECTED_BY_SLOW_PATH, %d conflicting" %
          (" ".join(paths), nlines, len(recs), nrep, len(malformed), len(unknown), len(rejected), len(conflicts)))
    for x in malformed[:10]:
        print("  malformed record line %s" % x)
    for x in unknown[:10]:
        print("  record of an unknown row %s" % x)
    for x in rejected[:10]:
        print("  rejected by the program's slow path %s" % x)
    for x in conflicts[:10]:
        print("  conflicting records %s" % x)
    if malformed:
        fails.append("%d malformed record lines" % len(malformed))
    if unknown:
        fails.append("%d records of an unknown row" % len(unknown))
    if rejected:
        fails.append("%d NEAR_REJECTED_BY_SLOW_PATH lines in the records" % len(rejected))
    if conflicts:
        fails.append("%d conflicting records" % len(conflicts))
    return recs


def check_records(recs, jobs, fails):
    """Item R4 on every record. -> number of records that fail."""
    t0 = time.time()
    probs = []
    byp = {}
    for (p, eid), (v, L, ex) in recs.items():
        why = []
        if L != ROWS.L[eid]:
            why.append("L %d is not the entry's %d" % (L, ROWS.L[eid]))
        if abs(v) > ROWS.L[eid]:
            why.append("|v| > L")
        if p < 11:
            why.append("p < 11")
        elif abs(v) > (p - 1) // 2:
            why.append("|v| > (p - 1)/2")
        isx = v in ROWS.exact[eid]
        if ex != (1 if isx else 0):
            why.append("exact flag %d but v %s the exact set" % (ex, "in" if isx else "not in"))
        if p <= ROWS.pfull[eid] and not isx:
            why.append("record below the window threshold that is not exact")
        for w in why:
            probs.append((p, eid, v, w))
        if p >= 2:
            byp.setdefault(p, []).append((eid, v))
    groups = sorted(byp.items())
    n = len(groups)
    nchunk = max(1, min(64, n // 2000))
    work = [(groups[n * i // nchunk:n * (i + 1) // nchunk], ROWS.defn) for i in range(nchunk)]
    if jobs > 1 and nchunk > 1:
        with Pool(jobs) as pool:
            parts = pool.map(check_record_group, work)
    else:
        parts = [check_record_group(w) for w in work]
    for part in parts:
        probs += part
    bad_keys = {(p, eid) for p, eid, v, w in probs}
    for p, eid, v, w in sorted(probs)[:20]:
        print("  RECORD p=%d row=%s v=%d: %s" % (p, ROWS.label[eid], v, w))
    reasons = sorted({w for _, _, _, w in probs})
    for w in reasons:
        fails.append("%s (%d records)" % (w, sum(1 for x in probs if x[3] == w)))
    print("records checked (label, L, |v| <= L and (p-1)/2, p >= 11 and prime, exact flag, R5f, the value by the "
          "definition): %s (%d primes, %.1f s)" % ("all %d pass" % len(recs) if not probs else
                                                   "%d FAIL" % len(bad_keys), n, time.time() - t0))
    return len(bad_keys)


def line_records(rec_sorted, rec_ps, a, b, rsel):
    """Records (p, eid, v) of rec_sorted with a <= p < b and eid in rsel."""
    i = bisect.bisect_left(rec_ps, a)
    j = bisect.bisect_left(rec_ps, b)
    return [r for r in rec_sorted[i:j] if (rsel >> r[1]) & 1]


def counts_of(rl):
    c = {"W": 0, "R": 0, "S": 0, "T": 0}
    nx, cs = 0, 0
    for p, eid, v in rl:
        c[ROWS.fam[eid]] += 1
        if v in ROWS.exact[eid]:
            nx += 1
        cs = (cs + (p % M61) * (((eid + 1) << 32) | (v & 0xffffffff))) % M61
    return {"rn": len(rl), "rnw": c["W"], "rnr": c["R"], "rns": c["S"], "rnt": c["T"], "rnx": nx, "rcs": cs}


def entry_tiling(lines, lo, hi):
    """Tiling of [lo, hi) by the intervals of lines (identical intervals once). -> (gaps, overlaps, prefix_end)."""
    ivs = sorted({(d["a"], d["b"]) for d in lines if lo <= d["a"] and d["b"] <= hi})
    gaps, overlaps = [], []
    pos, pend = lo, None
    for a, b in ivs:
        if a > pos:
            gaps.append((pos, a))
            if pend is None:
                pend = pos
        elif a < pos:
            overlaps.append((a, min(pos, b)))
        pos = max(pos, b)
    if pos < hi:
        gaps.append((pos, hi))
        if pend is None:
            pend = pos
    return gaps, overlaps, (hi if pend is None else pend)


# ------------------------------------------------------------------------------------------- recomputation
def small_primes(n):
    """Primes <= n (simple sieve)."""
    if n < 2:
        return []
    s = bytearray([1]) * (n + 1)
    s[0:2] = b"\x00\x00"
    for i in range(2, math.isqrt(n) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(range(i * i, n + 1, i)))
    return [i for i in range(n + 1) if s[i]]


def primes_in(a, b, base):
    """Primes in [a, b) by a segmented odd-only sieve; base = primes up to isqrt(b - 1)."""
    out = []
    if a <= 2 < b:
        out.append(2)
    start = max(a, 3) | 1  # first odd >= max(a, 3)
    SEG = 1 << 22          # odd numbers per segment
    lo = start
    while lo < b:
        n = min(SEG, (b - lo + 1) // 2)  # odd numbers lo, lo + 2, ..., lo + 2 (n - 1) < b
        seg = bytearray([1]) * n
        top = lo + 2 * (n - 1)
        for q in base:
            if q == 2:
                continue
            if q * q > top:
                break
            m = max(q * q, ((lo + q - 1) // q) * q)
            if m % 2 == 0:
                m += q
            if m > top:
                continue
            i = (m - lo) // 2
            seg[i::q] = bytearray(len(range(i, n, q)))
        if lo == 1:
            seg[0] = 0  # 1 is not prime
        out.extend(lo + 2 * i for i in range(n) if seg[i])
        lo += 2 * n
    return out


def primes_in_mr(a, b):
    """Primes in [a, b) by deterministic Miller-Rabin on every candidate."""
    out = [2] if a <= 2 < b else []
    n = max(a, 3) | 1
    while n < b:
        if is_prime(n):
            out.append(n)
        n += 2
    return out


def residue_stats(primes, rows_ents=None):
    """Prime count, M61 checksums and hits; with rows_ents = [(eid, d2, d3, d5, d7, L, pfull, exact set)] also the
    rows records (p, eid, s) by item R8: t_b = (b^p mod p^2 - b) / p, q_b = b^-1 t_b mod p, v = sum d_i q_i mod p,
    s the symmetric residue, rule R5f."""
    rs = [0, 0, 0, 0]
    hits = {k: [] for k in KS}
    rrec = []
    for p in primes:
        m = p * p
        r = [pow(c, p, m) for c in BASES]
        pm = p % M61
        for j in range(4):
            rs[j] = (rs[j] + (r[j] % M61) * pm) % M61
        if p <= 7:
            for k in KS:
                if is_hit_definition(p, k):
                    hits[k].append(p)
            continue
        r2, r3, r5, r7 = r
        kp = {2: r2, 3: r3, 5: r5, 7: r7, 4: r2 * r2 % m, 6: r2 * r3 % m, 8: r2 * r2 % m * r2 % m,
              9: r3 * r3 % m, 10: r2 * r5 % m}
        for k in KS:
            if kp[k] == k + p:
                hits[k].append(p)
        if rows_ents and p >= 11:
            q2, q3, q5, q7 = [((rb - b) // p) * pow(b, -1, p) % p for rb, b in zip(r, BASES)]
            h = (p - 1) // 2
            for eid, d2, d3, d5, d7, L, pfull, ex in rows_ents:
                v = (d2 * q2 + d3 * q3 + d5 * q5 + d7 * q7) % p
                s = v if v <= h else v - p
                if (-L <= s <= L) if p > pfull else (s in ex):
                    rrec.append((p, eid, s))
    return len(primes), rs, hits, rrec


def recompute_chunk(args):
    a, b, mr, rows_ents = args
    if mr:
        return residue_stats(primes_in_mr(a, b), rows_ents)
    base = small_primes(math.isqrt(b - 1))
    return residue_stats(primes_in(a, b, base), rows_ents)


def recompute_line(a, b, jobs, mr=False, rows_ents=None):
    width = b - a
    nchunks = max(1, min(4 * jobs, width // 10 ** 6 if not mr else width // 10 ** 4))
    edges = [a + width * i // nchunks for i in range(nchunks + 1)]
    work = [(x, y, mr, rows_ents) for x, y in zip(edges[:-1], edges[1:])]
    if jobs > 1 and len(work) > 1:
        with Pool(jobs) as pool:
            parts = pool.map(recompute_chunk, work)
    else:
        parts = [recompute_chunk(w) for w in work]
    n, rs, hits, rrec = 0, [0, 0, 0, 0], {k: [] for k in KS}, []
    for pn, prs, ph, prr in parts:
        n += pn
        rs = [(x + y) % M61 for x, y in zip(rs, prs)]
        for k in KS:
            hits[k] += ph[k]
        rrec += prr
    return n, rs, hits, rrec


# ------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--journal", required=True, nargs="+")
    ap.add_argument("--hits", nargs="*", default=[])
    ap.add_argument("--lo", default="0")
    ap.add_argument("--hi", default=None, help="end of the range to check (default: the largest b in the journals)")
    ap.add_argument("--ks", default=None, help="k whose coverage of [lo, hi) is required, e.g. 2,4,8 (default: every "
                                               "k with at least one line)")
    ap.add_argument("--b18")
    ap.add_argument("--brute", help="output of brute_force.py N: the journal's hits below N must be exactly these")
    ap.add_argument("--recompute", nargs="*", default=[], help="start points a of the lines to recompute")
    ap.add_argument("--recompute-mr", nargs="*", default=[], help="the same, primes by Miller-Rabin (narrow lines)")
    ap.add_argument("--recompute-sample", type=int, default=0,
                    help="also recompute this many lines of the covered prefix, drawn at random with --seed")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--summary")
    ap.add_argument("--accept-fault-lines", action="store_true",
                    help="positive controls only: read lines of a run with a planted fault (fault = 1) as data")
    ap.add_argument("--allow-partial", action="store_true",
                    help="a run in progress: report the covered prefix, do not fail on the uncovered rest")
    ap.add_argument("--records", nargs="+", default=[], help="records files of the rows add-on (items R4 to R9)")
    ap.add_argument("--rows-require", default=None, help="rows entries (selection SPEC) whose coverage of [lo, hi) "
                                                         "is required (needs --records)")
    ap.add_argument("--rows", action="store_true", help="shorthand for --rows-require all")
    ap.add_argument("--rows-json", default=os.path.join(rows_spec.ROOT, "rows", "rows.json"))
    ap.add_argument("--brute-rows", help="output of brute_rows.py N: the records below N must be exactly these")
    o = ap.parse_args()
    t0 = time.time()
    fails = []
    warnings = []
    if o.rows:
        o.rows_require = o.rows_require or "all"
    if (o.rows_require or o.brute_rows) and not o.records:
        print("check_journal: --rows-require, --rows and --brute-rows need --records", file=sys.stderr)
        return 2

    global ACCEPT_FAULT, ROWS
    ACCEPT_FAULT = o.accept_fault_lines
    if os.path.exists(o.rows_json):
        ROWS = RowsTable(o.rows_json)
    elif o.records:
        print("check_journal: %s not found" % o.rows_json, file=sys.stderr)
        return 2
    lines = []
    for path in o.journal:
        ls, bad = read_journal(path, parse_family_line)
        print("journal %s: %d valid lines, %d malformed (never coverage)" % (path, len(ls), len(bad)))
        for i, why in bad[:20]:
            print("  malformed line %d: %s" % (i, why))
        if bad:
            fails.append("%d malformed journal lines in %s (first: %s)" % (len(bad), path, bad[0][1]))
        lines += ls
    lo = parse_num(o.lo)
    hi = parse_num(o.hi) if o.hi else max([d["b"] for d in lines] + [lo])
    present = [k for k in KS if any(covers(d, k) for d in lines)]
    req = [int(x) for x in o.ks.split(",")] if o.ks else present
    print("bases in the journals: %s; k with lines: %s; k required: %s" %
          (sorted({d["bases"] for d in lines}), present, req))

    # per-k tiling, prime counts and hits
    terms, prefix = {}, {}
    total_primes, total_rs = None, None
    for k in KS:
        lk = [d for d in lines if covers(d, k)]
        if not lk:
            print("k=%-2d no line covers it" % k)
            terms[k], prefix[k] = [], lo
            if k in req:
                fails.append("k = %d required but not covered" % k)
            continue
        inside, conflicts, gaps, overlaps, outside, pend = dedupe_and_tile(lk, lo, hi, common_fields)
        prefix[k] = pend
        covered = sum(d["b"] - d["a"] for d in inside) - sum(y - x for x, y in overlaps)
        msg = []
        if overlaps:
            msg.append("%d overlapping lines" % len(overlaps))
        if conflicts:
            msg.append("%d conflicting duplicate lines" % len(conflicts))
        if gaps and not o.allow_partial and k in req:
            msg.append("%d gaps, first [%d, %d)" % (len(gaps), gaps[0][0], gaps[0][1]))
        # pi check: the running count starts at pi(lo) (lo = 0 or a power of ten) and is compared with pi(10^n) at
        # every line end that is a power of ten, including hi.
        pi_lo = 0 if lo == 0 else PI_POW10.get(lo)
        cum, pi_bad, pis = 0, [], []
        for d in inside:
            if d["b"] > pend:
                break
            cum += d["primes"]
            if pi_lo is not None and d["b"] in PI_POW10:
                pis.append(d["b"])
                if pi_lo + cum != PI_POW10[d["b"]]:
                    pi_bad.append(d["b"])
        if pi_lo is None:
            pi_text = "no pi check possible (lo is not 0 or a power of ten)"
        elif not pis:
            pi_text = "pi(10^n) not checked (no line of the covered prefix ends at a power of ten)"
        else:
            pi_text = "pi(10^n) - pi(lo) checked at %s: %s" % ([("10^%d" % round(math.log10(x))) for x in pis],
                                                            "equal" if not pi_bad else "DIFFERENT")
        if pi_bad:
            msg.append("prime count differs from pi(10^n) at %s" % pi_bad)
        tk = sorted(p for d in inside if d["b"] <= pend for p in d["h%d" % k])
        terms[k] = tk
        if total_primes is None:
            total_primes = sum(d["primes"] for d in inside if d["b"] <= pend)
            total_rs = [sum(d["rs%d" % b] for d in inside if d["b"] <= pend) % M61 for b in BASES]
        print("k=%-2d %d lines, covered %d of [%d, %d), prefix [%d, %d), %d gaps, %d overlaps; %s; hits %s" %
              (k, len(inside), covered, lo, hi, lo, pend, len(gaps), len(overlaps), pi_text,
               ", ".join(map(str, tk)) or "(none)"))
        for m in msg:
            if k in req:
                fails.append("k = %d: %s" % (k, m))
            print("  k=%d: %s" % (k, m))
    if total_primes is not None:
        print("first covered k's prefix totals: %d primes, checksums rs2 %d rs3 %d rs5 %d rs7 %d" %
              (total_primes, *total_rs))

    nbad = 0
    for k in KS:
        for p in terms[k]:
            if not (is_prime(p) and is_hit_definition(p, k)):
                print("  HIT k=%d p=%d FAILS the definition" % (k, p))
                nbad += 1
    if nbad:
        fails.append("%d hits fail the definition" % nbad)
    print("hits (each re-checked: p prime and (p+k)^(p-1) == 1 mod p^2): %s" %
          ("all %d confirmed" % sum(len(v) for v in terms.values()) if not nbad else "%d FAIL" % nbad))

    if o.brute:
        bt, bn = {}, None
        with open(o.brute, encoding="ascii") as f:
            for s in f:
                if s.startswith("k="):
                    k, rest = s.split(":", 1)
                    bt[int(k[2:])] = [int(x) for x in rest.replace("(none)", "").replace(",", " ").split()]
                elif s.startswith("RESULT:"):
                    bn = int(s.split(" below ")[1].split()[0].rstrip(","))
        if bn is None or sorted(bt) != list(KS) or any(bn > prefix[k] for k in req):
            fails.append("brute-force file unreadable or beyond a required k's covered prefix")
            print("brute force %s: unreadable or N beyond a covered prefix" % o.brute)
        else:
            mine = {k: [p for p in terms[k] if p < bn] for k in req}
            want = {k: bt[k] for k in req}
            same = mine == want
            print("brute force %s (definition, every prime below %d), k %s: %s" %
                  (o.brute, bn, req, "the journal's hits below %d are EXACTLY these" % bn if same else
                   "DIFFERENT: journal %s, brute force %s" % (mine, want)))
            if not same:
                fails.append("journal hits differ from the brute force below %d" % bn)

    if o.hits:
        fh, rejected = set(), 0
        for path in o.hits:
            with open_text(path) as f:
                for s in f:
                    w = s.split()
                    if not w:
                        continue
                    if w[0] == "HIT_REJECTED_BY_SLOW_PATH":
                        rejected += 1
                        continue
                    kv = dict(x.split("=", 1) for x in w[1:] if "=" in x)
                    if w[0] != "HIT" or kv.get("slowcheck") != "ok":
                        fails.append("unreadable hits-file line: %s" % s.strip()[:80])
                        continue
                    fh.add((int(kv["k"]), int(kv["p"])))
        jh = {(k, p) for k in KS for p in terms[k]}
        allj = {(k, p) for d in lines for k in KS for p in d["h%d" % k]}
        extra_file = sorted(fh - allj)
        missing_file = sorted(jh - fh)
        print("hits files %s: %d hits, %d rejected by the slow path; not in the journal: %s; journal hits missing "
              "from the files: %s" % (o.hits, len(fh), rejected, extra_file or "none", missing_file or "none"))
        if rejected or extra_file or missing_file:
            fails.append("hits files and journal disagree")

    if o.b18:
        bl, bbad = read_journal(o.b18, parse_b18_line)
        bhi = max(d["b"] for d in bl)
        binside, bconf, bgaps, bover, bout, bpre = dedupe_and_tile(bl, 0, bhi, lambda x, y: ["primes", "rsum", "hits"])
        bprimes = sum(d["primes"] for d in binside)
        brs = sum(d["rsum"] for d in binside) % M61
        bhits = sorted(p for d in binside for p in d["hits"])
        fam, _, _, _, _, _ = dedupe_and_tile([d for d in lines if covers(d, 2)], 0, bhi, common_fields)
        fprimes = sum(d["primes"] for d in fam)
        frs2 = sum(d["rs2"] for d in fam) % M61
        fh2 = sorted(p for d in fam for p in d["h2"])
        same = (bprimes, brs, bhits) == (fprimes, frs2, fh2) and not (bbad or bgaps or bover or bconf)
        print("b18 journal %s: %d primes, rsum %d, hits %s; family: %d primes, rs2 %d, k = 2 hits %s: %s" %
              (o.b18, bprimes, brs, bhits, fprimes, frs2, fh2, "AGREE" if same else "DISAGREE"))
        if not same or prefix[2] < bhi:
            fails.append("b18 cross-check failed")

    # ------------------------------------------------------------------------------- rows add-on (items R1 to R9)
    rows_lines = [d for d in lines if "rows" in d]
    acc = [d for d in rows_lines if d["_rows_acc"]]
    rows_active = bool(rows_lines or o.records)
    rec_sorted, rec_ps, recs = [], [], {}
    line_recs = {}
    rows_summary = ""
    if rows_active:
        # R1: the table
        if ROWS.problems:
            for x in ROWS.problems[:20]:
                print("  rows.json: %s" % x)
            fails.append("rows.json differs from its derivation (%d problems)" % len(ROWS.problems))
        print("rows.json %s: id %s, %d entries (W %d, R %d, S %d, T %d), every entry re-derived from its definition: "
              "%s" % (ROWS.path, ROWS.id, ROWS.n, *[ROWS.fam.count(f) for f in "WRST"],
                      "equal" if not ROWS.problems else "%d DIFFERENCES" % len(ROWS.problems)))
        other = [d for d in rows_lines if d["rows"] != ROWS.id]
        if other:
            warnings.append("%d lines of another row table (family only, never rows coverage)" % len(other))
            print("WARNING %d lines of another row table (family only, never rows coverage)" % len(other))
        nref = sum(1 for d in rows_lines if d["rows"] == ROWS.id and not d["_rows_acc"])
        print("rows lines: %d with the rows keys, %d accepted (table %s, rbad 0, rows_mismatch 0), %d refused for "
              "rbad or rows_mismatch" % (len(rows_lines), len(acc), ROWS.id, nref))
        # R3: duplicates
        seen, rdup = {}, []
        for d in acc:
            key = (d["a"], d["b"], d["_rsel"])
            if key in seen and any(seen[key][f] != d[f] for f in ROWS_COUNT_KEYS):
                rdup.append(key[:2])
            seen.setdefault(key, d)
        if rdup:
            fails.append("%d conflicting duplicate rows lines (first [%d, %d))" % (len(rdup), rdup[0][0], rdup[0][1]))
            print("  conflicting duplicate rows lines (same interval and rsel, different rn .. rcs): %s" % rdup[:10])

    if o.records:
        # R4: the records
        recs = read_records(o.records, fails)
        nfail_rec = check_records(recs, o.jobs, fails)
        rec_sorted = sorted((p, eid, v) for (p, eid), (v, L, ex) in recs.items())
        rec_ps = [r[0] for r in rec_sorted]
        # R5: records against the lines, orphans
        claimed = set()
        ndis = 0
        for d in acc:
            rl = line_records(rec_sorted, rec_ps, d["a"], d["b"], d["_rsel"])
            line_recs[id(d)] = rl
            claimed.update((p, eid) for p, eid, v in rl)
            got = counts_of(rl)
            diff = [k for k in ROWS_COUNT_KEYS if d[k] != got[k]]
            if diff:
                ndis += 1
                msg = "records file and journal disagree for [%d, %d): %s" % (
                    d["a"], d["b"], ", ".join("%s journal %d file %d" % (k, d[k], got[k]) for k in diff))
                print("  " + msg)
                fails.append(msg)
        orphans = [r for r in rec_sorted if (r[0], r[1]) not in claimed]
        print("records against the %d accepted rows lines: %d lines agree in rn, rnw, rnr, rns, rnt, rnx and rcs, "
              "%d disagree; %d records claimed" % (len(acc), len(acc) - ndis, ndis, len(claimed)))
        if orphans:
            w = "WARNING orphan records: %d (pass the definition, claimed by no accepted rows line)" % len(orphans) \
                if not nfail_rec else "WARNING orphan records: %d (claimed by no accepted rows line)" % len(orphans)
            print(w)
            for p, eid, v in orphans[:10]:
                print("  orphan p=%d row=%s v=%d" % (p, ROWS.label[eid], v))
            warnings.append("%d orphan records" % len(orphans))
        # R6: family hits against T<k> records at v = +1
        nx6 = 0
        for d in acc:
            for k in KS:
                e = ROWS.tk[k]
                if e is None or not (d["_rsel"] >> e) & 1:
                    continue
                fam = sorted(p for p in d["h%d" % k] if p >= 11)
                tr = sorted(p for p, eid, v in line_recs[id(d)] if eid == e and v == 1)
                nx6 += 1
                if fam != tr:
                    msg = "family hits h%d and T%d records at v = +1 differ in [%d, %d)" % (k, k, d["a"], d["b"])
                    print("  %s: h%d %s, T%d at +1 %s" % (msg, k, fam[:10], k, tr[:10]))
                    fails.append(msg)
        print("family hits against T<k> records at v = +1: %d (line, k) pairs compared" % nx6)

    # R7: coverage per entry
    rows_req = set()
    prefix_e = {}
    if rows_active and (rows_lines or o.rows_require):
        if o.rows_require:
            try:
                rows_req, _, _ = rows_spec.parse_spec(o.rows_require, {2, 3, 5, 7}, rows_spec.load_table(o.rows_json))
            except (rows_spec.SpecError, ValueError) as e:
                print("check_journal: --rows-require: %s" % e, file=sys.stderr)
                return 2
        sig_cache = {}
        groups = {}
        for d in acc:
            groups.setdefault(d["_rsel"], []).append(d)
        rsels = sorted(groups)
        per_fam = {f: [0, 0, []] for f in "WRST"}
        nreq_bad = 0
        for e in range(ROWS.n):
            sig = tuple(r for r in rsels if (r >> e) & 1)
            if sig not in sig_cache:
                sig_cache[sig] = entry_tiling([d for r in sig for d in groups[r]], lo, hi)
            gaps, overlaps, pend = sig_cache[sig]
            prefix_e[e] = pend if not overlaps else lo
            complete = not gaps and not overlaps
            f = ROWS.fam[e]
            per_fam[f][0 if complete else 1] += 1
            if not complete:
                why = ("first gap [%d, %d)" % gaps[0]) if gaps else ("overlap [%d, %d)" % overlaps[0])
                per_fam[f][2].append("%s %s%s" % (ROWS.label[e], why, " (required)" if e in rows_req else ""))
                if e in rows_req and (overlaps or not o.allow_partial):
                    nreq_bad += 1
        for f in "WRST":
            c, ic, lst = per_fam[f]
            print("rows %s: %d complete, %d incomplete%s" % (f, c, ic, ("; " + "; ".join(lst[:10]) +
                                                                       (" and %d more" % (len(lst) - 10)
                                                                        if len(lst) > 10 else "")) if lst else ""))
        if o.rows_require:
            print("rows required (--rows-require %s): %d entries, %d incomplete" % (o.rows_require, len(rows_req),
                                                                                  nreq_bad))
            if nreq_bad:
                fails.append("%d required row entries incomplete" % nreq_bad)
        rows_summary = "; rows: %d accepted lines, %d records%s" % (
            len(acc), len(recs), "" if not o.rows_require else ", %d required entries cover [%d, %d)%s" % (
                len(rows_req), lo, hi, "" if not nreq_bad else " except %d" % nreq_bad))

    # R9: brute force of the rows
    if o.brute_rows and ROWS is not None:
        brec, bn, bpass = set(), None, False
        with open(o.brute_rows, encoding="ascii") as f:
            for s in f:
                if s.startswith("BRUTE "):
                    kv = dict(x.split("=", 1) for x in s.split()[1:])
                    brec.add((int(kv["p"]), ROWS.index.get(kv["row"], -1), int(kv["v"])))
                elif s.startswith("RESULT:"):
                    mm = re.search(r"11 <= p < ([0-9]+)", s)
                    bn = int(mm.group(1)) if mm else None
                    bpass = s.startswith("RESULT: PASS")
        if bn is None or not bpass:
            fails.append("brute-rows file unreadable (no RESULT: PASS line with its N)")
            print("brute force of the rows %s: unreadable" % o.brute_rows)
        else:
            top = min(hi, bn)
            cov = [e for e in range(ROWS.n) if prefix_e.get(e, lo) >= top]
            covs = set(cov)
            mine = {r for r in rec_sorted if lo <= r[0] < top and r[1] in covs}
            want = {r for r in brec if lo <= r[0] < top and r[1] in covs}
            only_m, only_b = sorted(mine - want), sorted(want - mine)
            fmt = lambda xs: ", ".join("(%d, %s, %d)" % (p, ROWS.label[e] if e >= 0 else "?", v) for p, e, v in xs[:10])
            print("brute force of the rows %s (definition, every prime below %d): %d entries covered on [%d, %d), "
                  "%d skipped (not covered there); %s" % (
                      o.brute_rows, bn, len(cov), lo, top, ROWS.n - len(cov),
                      "the records below %d are EXACTLY the brute force's (%d records)" % (top, len(mine))
                      if not (only_m or only_b) else "DIFFERENT"))
            if only_m or only_b:
                msg = "records differ from the brute force: only in the records %s; only in the brute force %s" % (
                    fmt(only_m) or "none", fmt(only_b) or "none")
                print("  " + msg)
                fails.append(msg)

    specs = [(x, False) for x in o.recompute] + [(x, True) for x in o.recompute_mr]
    if o.recompute_sample:
        k0 = req[0] if req else 2
        pool_lines = sorted({d["a"] for d in lines if covers(d, k0) and lo <= d["a"] and d["b"] <= prefix[k0]})
        pick = sorted(random.Random(o.seed).sample(pool_lines, min(o.recompute_sample, len(pool_lines))))
        print("random sample of %d lines (seed %d): %s" % (len(pick), o.seed, pick))
        specs += [(str(a), False) for a in pick]
    for spec, mr in specs:
        a = parse_num(spec)
        cand = [d for d in lines if d["a"] == a]
        if not cand:
            fails.append("no line starts at %d" % a)
            print("recompute %d: no line starts there" % a)
            continue
        t1 = time.time()
        b = cand[0]["b"]
        rcand = [d for d in cand if d["_rows_acc"] and d["b"] == b] if o.records else []
        union = 0
        for d in rcand:
            union |= d["_rsel"]
        rows_ents = [(e, *ROWS.d[e], ROWS.L[e], ROWS.pfull[e], ROWS.exact[e]) for e in range(ROWS.n)
                     if (union >> e) & 1] if union else None
        n, rsr, hr, rrec = recompute_line(a, b, o.jobs, mr, rows_ents)
        hr = {k: sorted(v) for k, v in hr.items()}
        for d in cand:
            if d["b"] != b:
                fails.append("lines at %d with different ends" % a)
                continue
            on = bases_of(d)
            mine = (n, [rsr[j] if BASES[j] in on else 0 for j in range(4)],
                    {k: (hr[k] if K_BASES[k] <= on else []) for k in KS})
            theirs = (d["primes"], [d["rs2"], d["rs3"], d["rs5"], d["rs7"]], {k: sorted(d["h%d" % k]) for k in KS})
            ok = mine == theirs
            print("recompute%s [%d, %d) bases %s: %d primes, rs %s, hits %s in %.1f s: %s" %
                  (" (Miller-Rabin)" if mr else "", a, b, d["bases"], n, mine[1], {k: v for k, v in mine[2].items() if v},
                   time.time() - t1, "IDENTICAL to the journal line" if ok else
                   "DIFFERENT from the journal line %s" % (theirs,)))
            if not ok:
                fails.append("recompute of [%d, %d) bases %s differs" % (a, b, d["bases"]))
            if o.records and d.get("_rows_acc"):
                rmine = sorted(r for r in rrec if (d["_rsel"] >> r[1]) & 1)
                rtheirs = sorted(line_recs[id(d)])
                rok = rmine == rtheirs
                sm, st = set(rmine), set(rtheirs)
                print("rows recompute%s [%d, %d) (%d entries selected): %d records by the definition: %s" % (
                    " (Miller-Rabin)" if mr else "", a, b, bin(d["_rsel"]).count("1"), len(rmine),
                    "IDENTICAL to the line's records" if rok else "DIFFERENT: only recomputed %s, only in the records %s"
                    % ([(p, ROWS.label[e], v) for p, e, v in sorted(sm - st)[:10]],
                       [(p, ROWS.label[e], v) for p, e, v in sorted(st - sm)[:10]])))
                if not rok:
                    fails.append("rows recompute differs for [%d, %d)" % (a, b))
            elif "rows" in d and not o.records:
                print("rows recompute [%d, %d): not done (no --records given)" % (a, b))

    if o.summary:
        with open(o.summary, "w", encoding="ascii") as f:
            json.dump({"journals": o.journal, "lo": lo, "hi": hi, "prefix": {str(k): prefix[k] for k in KS},
                       "terms": {str(k): terms[k] for k in KS}, "failures": fails, "warnings": warnings}, f, indent=1)
            f.write("\n")
    status = "PASS" if not fails else "FAIL"
    pend = min(prefix[k] for k in req) if req else lo
    print("RESULT: %s. k %s: [%d, %d) covered by the journal lines, %s primes, %d hits all confirmed from the "
          "definition%s%s%s%s (%.1f s)" % (status, ",".join(map(str, req)), lo, pend,
                                           total_primes if total_primes is not None else 0,
                                           sum(len(terms[k]) for k in req), "" if pend == hi else
                                           "; [%d, %d) NOT covered yet" % (pend, hi), rows_summary,
                                           "" if not warnings else "; warnings: " + "; ".join(warnings),
                                           "" if not fails else "; failures: " + "; ".join(fails), time.time() - t0))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())

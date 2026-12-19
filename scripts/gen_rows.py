#!/usr/bin/env python3
"""Generator of the row table of the rows add-on (PLAN_ROWS_V2, 2026-12-12): the single source of truth.

The rows add-on evaluates, for every prime p, 217 "entries", each a fixed integer combination
v_e(p) == d2 q2 + d3 q3 + d5 q5 + d7 q7 (mod p) of the Fermat quotients q_b = q_p(b) of the bases 2, 3, 5, 7:

  ids   0..139  W<a>        q_p(a) for the 140 7-smooth a in [2, 1000]          kind q, d = e(a)
  ids 140..161  R<B+1>/<B>  q_p((B+1)/B) for the 22 consecutive 7-smooth pairs   kind q, d = e(B+1) - e(B)
                            except 2/1 (Stormer, Lehmer 1964)
  ids 162..171  S3-2-1, S5-3-2, P3..P10   (sum_j lambda_j j^p - sum_j lambda_j j)/p mod p
                                                                                 kind s, d = sum_j lambda_j j e(j)
  ids 172..216  T<a>        t_a = a q_p(a) for the 45 7-smooth a in [2, 100]     kind t, d = a e(a)

Window L = 65536 for W3, W5, W7, else 1000. Recording rule R5f (amended Q5): (p, e) is a record iff
p > pfull = 2L + 1 and |sym(v)| <= L, or p <= pfull and sym(v) is in the exact set X_e ({0} for kinds q and s,
{-1, +1} for kind t). Filter classes: c0 = W and R entries with L = 1000 (margin 78), c1 = W3, W5, W7 (margin 6),
c2 = S (margin 594), c3 = T (margin 3456); the entry margin is 6 sum_i |d_i| (PLAN_ROWS_V2 section 4.4, F3).

All rules are constants of this script (DESIGN.md section 7, PLAN_ROWS_V2 section 1), nothing is read. It writes
  rows/rows.json        canonical JSON (sorted keys, no spaces, ASCII, one entry per line, final newline)
  src/rows_table.h      FqRow table, host definition table, labels, selection atoms, class constants, FQ_ROWS_ID
  src/rows_filter.cuh   the generated straight-line filter fq_rows_filter_any<MASK> / fq_rows_filter_bits<MASK>
FQ_ROWS_ID = the first 16 hex digits of sha256(rows/rows.json).

Usage: python3 scripts/gen_rows.py [--check]
  --check  regenerates in memory and compares byte for byte with the three files on disk (gate R-gen), exit 1 on any
           difference, nothing written.
Standard library only.
Verification discipline: every count and vector asserted against the plan's numbers (PLAN_ROWS_V2 section 3.1),
the consecutive-pair list re-searched to 10^12 on every run; the emitted filter is checked against its contract on
the emulator by gate R0.
"""
import hashlib
import json
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
BASES = (2, 3, 5, 7)
BASE_BIT = {2: 1, 3: 2, 5: 4, 7: 8}
FAMILIES = ("W", "R", "S", "T")
FAM_BIT = {"W": 1, "R": 2, "S": 4, "T": 8}
KIND_CODE = {"q": 0, "s": 1, "t": 2}
CLASSES = [  # id, L, margin (PLAN_ROWS_V2 3.1)
    (0, 1000, 78),
    (1, 65536, 6),
    (2, 1000, 594),
    (3, 1000, 3456),
]
# Expected supported counts per base mask (PLAN_ROWS_V2 3.1 table): bases -> (W, R, S, T, total)
SUPPORTED = {
    "2": (9, 0, 0, 6, 15), "3": (6, 0, 0, 4, 10), "5": (4, 0, 0, 2, 6), "7": (3, 0, 0, 2, 5),
    "23": (39, 3, 3, 19, 64), "25": (28, 1, 0, 14, 43), "35": (18, 0, 0, 9, 27), "27": (24, 1, 0, 12, 37),
    "37": (15, 0, 0, 8, 23), "57": (11, 0, 0, 5, 16), "235": (85, 9, 6, 33, 133), "237": (73, 8, 3, 29, 113),
    "257": (55, 3, 0, 22, 80), "357": (36, 0, 0, 14, 50), "2357": (140, 22, 10, 45, 217),
}
# Expected coefficient vectors of the ratio and sum entries (PLAN_ROWS_V2 3.1)
EXPECTED_D = {
    "R3/2": (-1, 1, 0, 0), "R4/3": (2, -1, 0, 0), "R5/4": (-2, 0, 1, 0), "R6/5": (1, 1, -1, 0),
    "R7/6": (-1, -1, 0, 1), "R8/7": (3, 0, 0, -1), "R9/8": (-3, 2, 0, 0), "R10/9": (1, -2, 1, 0),
    "R15/14": (-1, 1, 1, -1), "R16/15": (4, -1, -1, 0), "R21/20": (-2, 1, -1, 1), "R25/24": (-3, -1, 2, 0),
    "R28/27": (2, -3, 0, 1), "R36/35": (2, 2, -1, -1), "R49/48": (-4, -1, 0, 2), "R50/49": (1, 0, 2, -2),
    "R64/63": (6, -2, 0, -1), "R81/80": (-4, 4, -1, 0), "R126/125": (1, 2, -3, 1), "R225/224": (-5, 2, 2, -1),
    "R2401/2400": (-5, -1, -2, 4), "R4375/4374": (-1, -7, 4, 1), "S3-2-1": (-2, 3, 0, 0), "S5-3-2": (-2, -3, 5, 0),
    "P3": (2, 3, 0, 0), "P4": (10, 3, 0, 0), "P5": (10, 3, 5, 0), "P6": (16, 9, 5, 0), "P7": (16, 9, 5, 7),
    "P8": (40, 9, 5, 7), "P9": (40, 27, 5, 7), "P10": (50, 27, 15, 7),
}


def expo(a):
    """Exponent vector (e2, e3, e5, e7) of a 7-smooth a, or None."""
    e = []
    for b in BASES:
        k = 0
        while a % b == 0:
            a //= b
            k += 1
        e.append(k)
    return tuple(e) if a == 1 else None


def smooth_upto(n):
    out = [1]
    for b in BASES:
        nxt = []
        for x in out:
            y = x
            while y <= n:
                nxt.append(y)
                y *= b
        out = nxt
    return sorted(out)


def consecutive_pairs(limit):
    s = smooth_upto(limit)
    return [(x, x + 1) for x, y in zip(s, s[1:]) if y == x + 1]


def vec_add(u, v, c=1):
    return tuple(a + c * b for a, b in zip(u, v))


def supp_of(d):
    return "".join(str(b) for b, x in zip(BASES, d) if x != 0)


def build_entries():
    pairs = consecutive_pairs(10 ** 12)
    assert pairs == [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (14, 15), (15, 16),
                     (20, 21), (24, 25), (27, 28), (35, 36), (48, 49), (49, 50), (63, 64), (80, 81), (125, 126),
                     (224, 225), (2400, 2401), (4374, 4375)], pairs
    ents = []

    def add(label, family, kind, L, d, defn, e):
        cls = 3 if kind == "t" else 2 if kind == "s" else (1 if L == 65536 else 0)
        ents.append({
            "id": len(ents), "label": label, "family": family, "kind": kind, "L": L, "pfull": 2 * L + 1,
            "exact": [-1, 1] if kind == "t" else [0], "def": defn, "e": list(e) if e is not None else None,
            "d": list(d), "supp": supp_of(d), "margin": 6 * sum(abs(x) for x in d), "class": cls,
        })

    for a in smooth_upto(1000)[1:]:
        e = expo(a)
        add("W%d" % a, "W", "q", 65536 if a in (3, 5, 7) else 1000, e, {"type": "W", "a": a}, e)
    for b, b1 in pairs[1:]:
        d = vec_add(expo(b1), expo(b), -1)
        add("R%d/%d" % (b1, b), "R", "q", 1000, d, {"type": "R", "num": b1, "den": b}, d)
    sums = [("S3-2-1", {3: 1, 2: -1, 1: -1}), ("S5-3-2", {5: 1, 3: -1, 2: -1})]
    sums += [("P%d" % n, {j: 1 for j in range(1, n + 1)}) for n in range(3, 11)]
    for label, lam in sums:
        d = (0, 0, 0, 0)
        for j, c in lam.items():
            d = vec_add(d, tuple(j * x for x in expo(j)), c)
        add(label, "S", "s", 1000, d, {"type": "S", "lambda": {str(j): c for j, c in sorted(lam.items())}}, None)
    for a in smooth_upto(100)[1:]:
        e = expo(a)
        add("T%d" % a, "T", "t", 1000, tuple(a * x for x in e), {"type": "T", "a": a}, e)
    return ents


def atoms_of(ents):
    atoms = {"all": [x["id"] for x in ents]}
    for f in FAMILIES:
        atoms[f] = [x["id"] for x in ents if x["family"] == f]
    for bs in SUPPORTED:
        atoms["b" + bs] = [x["id"] for x in ents if set(x["supp"]) <= set(bs)]
    return atoms


def check_entries(ents):
    fam = [x["family"] for x in ents]
    assert (fam.count("W"), fam.count("R"), fam.count("S"), fam.count("T")) == (140, 22, 10, 45)
    assert len(ents) == 217
    labels = [x["label"] for x in ents]
    assert len(set(labels)) == 217
    for x in ents:
        assert x["supp"], x
        assert max(abs(v) for v in x["d"]) < 2 ** 9, x
        assert x["margin"] <= CLASSES[x["class"]][2], x
        assert x["L"] == CLASSES[x["class"]][1], x
        assert 2 * (x["L"] + 1 + CLASSES[x["class"]][2]) < 2 ** 31
        if x["label"] in EXPECTED_D:
            assert tuple(x["d"]) == EXPECTED_D[x["label"]], (x["label"], x["d"])
    for c, L, m in CLASSES:
        assert max(x["margin"] for x in ents if x["class"] == c) == m, c
    for bs, want in SUPPORTED.items():
        got = [sum(1 for x in ents if x["family"] == f and set(x["supp"]) <= set(bs)) for f in FAMILIES]
        assert tuple(got + [sum(got)]) == want, (bs, got, want)
    kinds = {"q": (9, 13), "s": (50, 99), "t": (480, 576)}
    for k, (mx, ms) in kinds.items():
        assert max(max(abs(v) for v in x["d"]) for x in ents if x["kind"] == k) == mx, k
        assert max(sum(abs(v) for v in x["d"]) for x in ents if x["kind"] == k) == ms, k
    assert sum(1 for x in ents if x["family"] == "W" and is_perfect_power(x["def"]["a"])) == 31


def is_perfect_power(a):
    e = [v for v in expo(a) if v]
    from math import gcd
    g = 0
    for v in e:
        g = gcd(g, v)
    return g > 1


def rows_json_bytes(ents):
    atoms = atoms_of(ents)
    classes = [{"id": c, "L": L, "margin": m} for c, L, m in CLASSES]
    dump = lambda o: json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    s = "{\"atoms\":{\n"
    s += ",\n".join(dump(k) + ":" + dump(atoms[k]) for k in sorted(atoms))
    s += "\n},\"classes\":" + dump(classes) + ",\"entries\":[\n"
    s += ",\n".join(dump(x) for x in ents)
    s += "\n],\"generator\":\"gen_rows.py\",\"record_rule\":\"R5f\",\"version\":2}\n"
    obj = json.loads(s)   # the file must be valid JSON and carry exactly what was built
    assert obj["entries"] == ents and obj["atoms"] == atoms
    return s.encode("ascii")


def c_label(x):
    return "\"%s\"" % x


def table_h(ents, rows_id):
    atoms = atoms_of(ents)
    L = []
    L.append("// rows_table.h - GENERATED by scripts/gen_rows.py from its own constants (do not edit), the row table of")
    L.append("// the rows add-on (PLAN_ROWS_V2 section 3). The same data as rows/rows.json, whose sha256 prefix is")
    L.append("// FQ_ROWS_ID.")
    L.append("// Verification discipline: generated, regenerated and compared byte for byte by gate R-gen.")
    L.append("#pragma once")
    L.append("#include <cstdint>")
    L.append("")
    L.append("#define FQ_NROWS 217")
    L.append("#define FQ_ROWS_ID \"%s\"" % rows_id)
    L.append("#define FQ_NCLS 4")
    L.append("#define FQ_SELW 7            // 32-bit words of an entry set (7 x 32 >= 217)")
    L.append("#define FQ_FAM_W 1u")
    L.append("#define FQ_FAM_R 2u")
    L.append("#define FQ_FAM_S 4u")
    L.append("#define FQ_FAM_T 8u")
    L.append("")
    L.append("// d: coefficient vector on (q2, q3, q5, q7). family 0 W, 1 R, 2 S, 3 T. kind 0 q, 1 s, 2 t. cls: filter class.")
    L.append("// supp: base mask of the support (bit 0 = 2, 1 = 3, 2 = 5, 3 = 7). Exact set {ex0} (nex 1) or {ex0, ex1}")
    L.append("// (nex 2). pfull = 2L + 1: at p <= pfull only exact values are records (rule R5f).")
    L.append("struct FqRow {")
    L.append("    int32_t d[4];")
    L.append("    uint32_t L, margin, pfull;")
    L.append("    uint8_t family, kind, cls, supp;")
    L.append("    int8_t ex0, ex1;")
    L.append("    uint8_t nex, pad;")
    L.append("};")
    L.append("")
    L.append("static const FqRow FQ_ROW_TABLE[FQ_NROWS] = {")
    for x in ents:
        sm = sum(BASE_BIT[int(c)] for c in x["supp"])
        ex = x["exact"]
        L.append("    {{%d, %d, %d, %d}, %du, %du, %du, %d, %d, %d, %d, %d, %d, %d, 0},   // %d %s" % (
            x["d"][0], x["d"][1], x["d"][2], x["d"][3], x["L"], x["margin"], x["pfull"], FAMILIES.index(x["family"]),
            KIND_CODE[x["kind"]], x["class"], sm, ex[0], ex[1] if len(ex) > 1 else 0, len(ex), x["id"], x["label"]))
    L.append("};")
    L.append("")
    L.append("// Host definition table: type 0 W (a), 1 R (num, den), 2 S (lambda[j], j = 0..10), 3 T (a).")
    L.append("struct FqRowDef {")
    L.append("    uint8_t type;")
    L.append("    uint32_t a, num, den;")
    L.append("    int8_t lambda[11];")
    L.append("};")
    L.append("")
    L.append("static const FqRowDef FQ_ROW_DEF[FQ_NROWS] = {")
    for x in ents:
        df = x["def"]
        t = FAMILIES.index(df["type"])
        a = df.get("a", 0)
        num, den = df.get("num", 0), df.get("den", 0)
        lam = [0] * 11
        for j, c in df.get("lambda", {}).items():
            lam[int(j)] = c
        L.append("    {%d, %du, %du, %du, {%s}},   // %s" % (t, a, num, den, ", ".join(str(v) for v in lam), x["label"]))
    L.append("};")
    L.append("")
    L.append("static const char* const FQ_ROW_LABEL[FQ_NROWS] = {")
    for i in range(0, 217, 10):
        L.append("    " + " ".join(c_label(x["label"]) + "," for x in ents[i:i + 10]))
    L.append("};")
    L.append("")
    names = sorted(atoms)
    L.append("// Selection atoms (PLAN_ROWS_V2 5.2): all, the families W R S T, the base atoms b<B> (entries whose support")
    L.append("// lies inside B). Entry sets as 7 words, bit e of word e >> 5 = entry e.")
    L.append("#define FQ_NATOMS %d" % len(names))
    L.append("static const char* const FQ_ATOM_NAME[FQ_NATOMS] = {%s};" % ", ".join(c_label(n) for n in names))
    L.append("static const uint32_t FQ_ATOM_MASK[FQ_NATOMS][FQ_SELW] = {")
    for n in names:
        w = [0] * 7
        for i in atoms[n]:
            w[i >> 5] |= 1 << (i & 31)
        L.append("    {%s},   // %s" % (", ".join("0x%08xu" % v for v in w), n))
    L.append("};")
    L.append("")
    L.append("static const uint32_t FQ_CLS_L[FQ_NCLS] = {%s};" % ", ".join("%du" % c[1] for c in CLASSES))
    L.append("static const uint32_t FQ_CLS_MARGIN[FQ_NCLS] = {%s};" % ", ".join("%du" % c[2] for c in CLASSES))
    L.append("// The same class constants as macros (usable in device code): window L_c and margin of class c.")
    for c, Lc, m in CLASSES:
        L.append("#define FQ_CLS_L_%d %du" % (c, Lc))
        L.append("#define FQ_CLS_MARGIN_%d %du" % (c, m))
    L.append("#define FQ_KIND_Q 0")
    L.append("#define FQ_KIND_S 1")
    L.append("#define FQ_KIND_T 2")
    return ("\n".join(L) + "\n").encode("ascii")


# ------------------------------------------------------------------------------------------------ the filter
VAR = {2: "f2", 3: "f3", 5: "f5", 7: "f7"}


def linear_expr(d, const):
    """u32 expression const + sum d_i f_i (wraps mod 2^32)."""
    s = const
    for b, c in zip(BASES, d):
        if c == 0:
            continue
        term = VAR[b] if abs(c) == 1 else "%du * %s" % (abs(c), VAR[b])
        s += (" + " if c > 0 else " - ") + term
    return s


def filter_items(ents):
    """The ONE list from which both filter functions are emitted: a sequence of ('line', text) structural lines and
    ('emit', id, expr) entry tests, expr being a u32 comparison that is the entry's pass condition."""
    by_label = {x["label"]: x for x in ents}
    items = []
    items.append(("line", "if (fam_on & (FQ_FAM_W | FQ_FAM_T)) {"))
    items.append(("line", "    const u32 c0 = TA0;"))
    items.append(("line", "    const u32 D10 = TA1 - TA0;   // W3, W5, W7: the class 1 threshold"))
    items.append(("line", "    (void)c0; (void)D10;"))

    def lpf(a):
        return max([b for b in BASES if a % b == 0], default=1)

    def node(a, depth, ind):
        # entries at node a (chain value c<depth> = Phi_W<a> + T0)
        cv = "c%d" % depth
        if a > 1:
            w = by_label["W%d" % a]
            if w["class"] == 1:
                items.append(("emit", w["id"], "(u32)(%s + D10) <= U1" % cv, ind))
            else:
                items.append(("emit", w["id"], "%s <= U0" % cv, ind))
            if a <= 100:
                t = by_label["T%d" % a]
                items.append(("emit", t["id"], "(u32)((%s - TA0) * %du + TA3) <= U3" % (cv, a), ind))
        for b in BASES:
            if b < lpf(a) or a * b > 1000:
                continue
            items.append(("line", "%sif constexpr ((MASK & %d) != 0) {" % (ind, BASE_BIT[b])))
            items.append(("line", "%s    const u32 c%d = %s + %s;   // node %d" % (ind, depth + 1, cv, VAR[b], a * b)))
            node(a * b, depth + 1, ind + "    ")
            items.append(("line", "%s}" % ind))

    node(1, 0, "    ")
    items.append(("line", "}"))
    for fam, flag, cls in (("R", "FQ_FAM_R", 0), ("S", "FQ_FAM_S", 2)):
        items.append(("line", "if (fam_on & %s) {" % flag))
        for x in ents:
            if x["family"] != fam:
                continue
            sm = sum(BASE_BIT[int(c)] for c in x["supp"])
            items.append(("line", "    if constexpr ((MASK & %d) == %d) {" % (sm, sm)))
            items.append(("emit", x["id"], "(u32)(%s) <= U%d" % (linear_expr(x["d"], "TA%d" % cls), cls), "        "))
            items.append(("line", "    }"))
        items.append(("line", "}"))
    return items


def filter_cuh(ents, rows_id):
    items = filter_items(ents)
    emitted = sorted(it[1] for it in items if it[0] == "emit")
    assert emitted == list(range(217)), "every entry emitted exactly once"
    # every W / T emission sits inside the if constexpr of each of its bases (DFS subtree rule)
    H = []
    H.append("// rows_filter.cuh - GENERATED by scripts/gen_rows.py (do not edit): the straight-line rows filter of the rows")
    H.append("// add-on (PLAN_ROWS_V2 3.2 step 4, 4.4 F3), table %s." % rows_id)
    H.append("//")
    H.append("// Contract: an emitted entry e passes iff (sum_i d_e,i f_i + T[c(e)]) mod 2^32 <= T2[c(e)], with T2 = 2T,")
    H.append("// f_i the 32-bit fractions of q_i and T[c] the threshold of e's filter class c. Both functions are emitted from")
    H.append("// one list of per-entry tests. W / T entries: a DFS over a -> a b (b >= the largest prime factor of a), chain")
    H.append("// value c = Phi_W<a> + T[0], the subtree of a b under if constexpr (MASK & bit of b). R / S entries: the")
    H.append("// linear form under if constexpr ((MASK & SUPP) == SUPP). Three warp-uniform family block guards on fam_on.")
    H.append("// Entries that MASK cannot compute emit no test and no bit. fq_rows_filter_bits is for gate R0 only.")
    H.append("// Verification discipline: generated, compared byte for byte by gate R-gen, the contract checked by gate R0.")
    H.append("#pragma once")
    H.append("#include \"dev_arith.cuh\"")
    H.append("#include \"rows_table.h\"")
    H.append("")

    def fn(kind):
        F = []
        if kind == "any":
            F.append("template <int MASK>")
            F.append("HD bool fq_rows_filter_any(u32 f2, u32 f3, u32 f5, u32 f7, const u32* T, const u32* T2, u32 fam_on) {")
            F.append("    bool any = false;")
        else:
            F.append("template <int MASK>")
            F.append("HD void fq_rows_filter_bits(u32 f2, u32 f3, u32 f5, u32 f7, const u32* T, const u32* T2, u32 fam_on,")
            F.append("                            u32* bits) {")
            F.append("    for (int w = 0; w < FQ_SELW; ++w) bits[w] = 0;")
        F.append("    (void)f2; (void)f3; (void)f5; (void)f7;")
        F.append("    const u32 TA0 = T[0], TA1 = T[1], TA2 = T[2], TA3 = T[3];")
        F.append("    const u32 U0 = T2[0], U1 = T2[1], U2 = T2[2], U3 = T2[3];")
        F.append("    (void)TA0; (void)TA1; (void)TA2; (void)TA3; (void)U0; (void)U1; (void)U2; (void)U3;")
        for it in items:
            if it[0] == "line":
                F.append("    " + it[1])
            else:
                _, eid, expr, ind = it
                if kind == "any":
                    F.append("    %sany |= (%s);   // %d" % (ind, expr, eid))
                else:
                    F.append("    %sbits[%d] |= (u32)(%s) << %d;   // %d" % (ind, eid >> 5, expr, eid & 31, eid))
        if kind == "any":
            F.append("    return any;")
        F.append("}")
        return F

    out = H + fn("any") + [""] + fn("bits")
    text = "\n".join(out) + "\n"
    return text.encode("ascii")


def generate():
    ents = build_entries()
    check_entries(ents)
    rj = rows_json_bytes(ents)
    rows_id = hashlib.sha256(rj).hexdigest()[:16]
    return {
        os.path.join(ROOT, "rows", "rows.json"): rj,
        os.path.join(ROOT, "src", "rows_table.h"): table_h(ents, rows_id),
        os.path.join(ROOT, "src", "rows_filter.cuh"): filter_cuh(ents, rows_id),
    }, rows_id, ents


def main():
    check = "--check" in sys.argv[1:]
    files, rows_id, ents = generate()
    if check:
        bad = 0
        for path, data in files.items():
            try:
                with open(path, "rb") as f:
                    disk = f.read()
            except OSError:
                disk = None
            same = disk == data
            print("%s %s" % ("SAME" if same else "DIFFERENT", os.path.relpath(path, ROOT)))
            bad += 0 if same else 1
        print("RESULT: %s. gen_rows --check: %d of 3 generated files identical to the files on disk, table id %s"
              % ("PASS" if bad == 0 else "FAIL", 3 - bad, rows_id))
        sys.exit(1 if bad else 0)
    for path, data in files.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        print("wrote %s (%d bytes)" % (os.path.relpath(path, ROOT), len(data)))
    fam = [x["family"] for x in ents]
    print("RESULT: PASS. 217 entries (W %d, R %d, S %d, T %d), 15 supported counts as in PLAN_ROWS_V2 3.1, table id %s"
          % (fam.count("W"), fam.count("R"), fam.count("S"), fam.count("T"), rows_id))


if __name__ == "__main__":
    main()

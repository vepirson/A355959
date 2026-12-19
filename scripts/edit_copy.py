#!/usr/bin/env python3
"""Writes an edited COPY of a records file or a journal, for the planted-edit gates of the rows add-on (PLAN_ROWS_V2
section 8, gates R3 d, R3 e, R9 c and c'). The source file is only read, every other byte is copied unchanged.

Usage:
  python3 edit_copy.py record SRC DST --line N --v-plus K
      line N (1-based) of the records file SRC must be a NEAR record line: its v is replaced by v + K (the L, exact
      and run fields are kept), so the record no longer satisfies its definition (gate R3 d: the checker must fail
      with "record fails the definition").
  python3 edit_copy.py journal SRC DST --key KEY --plus X [--line N]
      the integer key KEY of every journal line that has it (or of line N only) is replaced by KEY + X, reduced
      mod 2^61 - 1 for the checksum keys rs2 .. rs7 and rcs (gate R3 e: "records file and journal disagree").
  python3 edit_copy.py journal SRC DST --clear-sel LABEL [--line N]
      the bit of the rows entry LABEL is cleared in rreq and in rsel of every rows line (gate R9 c: the line no
      longer claims LABEL's records, "records file and journal disagree", the records become orphans).
  python3 edit_copy.py journal SRC DST --clear-sel-only LABEL [--line N]
      the same in rsel only (gate R9 c': "rsel is not rreq AND supported(bases)").
DST must differ from SRC. Prints what was changed and one RESULT line, exit 0 iff at least one edit was made.
Standard library only.
Verification discipline: a copy with exactly the stated edit, the source never written.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rows_spec  # noqa: E402  (labels -> entry ids from rows/rows.json)

M61 = (1 << 61) - 1
MOD_KEYS = ("rs2", "rs3", "rs5", "rs7", "rcs")


def opt(argv, name, conv=str):
    if name in argv:
        i = argv.index(name)
        v = argv[i + 1]
        del argv[i:i + 2]
        return conv(v)
    return None


def main():
    argv = sys.argv[1:]
    if len(argv) < 3 or argv[0] not in ("record", "journal"):
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    kind, src, dst = argv[0], argv[1], argv[2]
    rest = argv[3:]
    if os.path.abspath(src) == os.path.abspath(dst):
        print("edit_copy: DST must differ from SRC", file=sys.stderr)
        sys.exit(2)
    with open(src, encoding="ascii", newline="") as f:
        lines = f.read().split("\n")
    nedit = 0
    if kind == "record":
        n = opt(rest, "--line", int)
        k = opt(rest, "--v-plus", int)
        if n is None or k is None or rest or not 1 <= n <= len(lines):
            print("edit_copy: record needs --line N (inside the file) and --v-plus K", file=sys.stderr)
            sys.exit(2)
        s = lines[n - 1]
        m = re.match(r"^(NEAR p=[0-9]+ row=\S+ L=[0-9]+ v=)(-?[0-9]+)( .*)$", s)
        if not m:
            print("edit_copy: line %d is not a NEAR record line: %s" % (n, s[:120]), file=sys.stderr)
            sys.exit(2)
        lines[n - 1] = "%s%d%s" % (m.group(1), int(m.group(2)) + k, m.group(3))
        print("line %d: %s\n     -> %s" % (n, s, lines[n - 1]))
        nedit = 1
    else:
        key = opt(rest, "--key")
        plus = opt(rest, "--plus", int)
        clear = opt(rest, "--clear-sel")
        clear_only = opt(rest, "--clear-sel-only")
        only = opt(rest, "--line", int)
        modes = [x is not None for x in (key, clear, clear_only)]
        if rest or sum(modes) != 1 or (key is not None) != (plus is not None):
            print("edit_copy: journal needs exactly one of --key K --plus X, --clear-sel LABEL, --clear-sel-only LABEL",
                  file=sys.stderr)
            sys.exit(2)
        bit = None
        if clear or clear_only:
            table = rows_spec.load_table()
            lab = clear or clear_only
            if lab not in table.index:
                print("edit_copy: unknown row label %s" % lab, file=sys.stderr)
                sys.exit(2)
            bit = 1 << table.index[lab]
        for i, s in enumerate(lines):
            if not s.strip() or (only is not None and i + 1 != only):
                continue
            new = s
            if key is not None:
                m = re.search(r'"%s":([0-9]+)([,}])' % re.escape(key), s)
                if m:
                    v = int(m.group(1)) + plus
                    if key in MOD_KEYS:
                        v %= M61
                    new = s[:m.start()] + '"%s":%d%s' % (key, v, m.group(2)) + s[m.end():]
            else:
                for k in (("rsel",) if clear_only else ("rreq", "rsel")):
                    m = re.search(r'"%s":"([0-9a-f]{55})"' % k, new)
                    if m:
                        v = int(m.group(1), 16) & ~bit
                        new = new[:m.start()] + '"%s":"%055x"' % (k, v) + new[m.end():]
            if new != s:
                lines[i] = new
                nedit += 1
                print("line %d edited" % (i + 1))
    with open(dst, "w", encoding="ascii", newline="") as f:
        f.write("\n".join(lines))
    print("RESULT: %s. edit_copy %s: %s -> %s, %d line(s) edited." % ("PASS" if nedit else "FAIL", kind, src, dst,
                                                                    nedit))
    sys.exit(0 if nedit else 1)


if __name__ == "__main__":
    main()

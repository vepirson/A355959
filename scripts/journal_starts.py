#!/usr/bin/env python3
"""Prints the start points a of the lines of a journal with status "done", space separated (for check_journal.py
--recompute in the gates).

Usage: python3 journal_starts.py JOURNAL
Verification discipline: reads the journal only, exact integers.
"""
import json
import sys


def main():
    starts = []
    with open(sys.argv[1], encoding="ascii") as f:
        for s in f:
            try:
                d = json.loads(s)
            except ValueError:
                continue
            if d.get("status") == "done":
                starts.append(d["a"])
    print(" ".join(str(a) for a in sorted(set(starts))))


if __name__ == "__main__":
    main()

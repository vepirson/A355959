#!/bin/bash
# gates_emu.sh - gates E1..E8 (and the card gate E9, run only when named) of fqgpu on the CPU emulator (bin/fqgpu_emu), against Python pow, the CPU program
# fqfamily (bin/fqfamily_cpu, built by build_emu.sh from a clone of vepirson/A355963 in ../A355963) and the independent checker.
# Rows add-on (2026-12-12): FQ_ROWS=SPEC runs the search gates with --rows SPEC and checks their records (gate R4 of
# PLAN_ROWS_V2, see the block above emu_search below), FQ_ROWS_E6 the selection of E6 (default T).
# Usage: bash scripts/gates_emu.sh [E1 E2 ... E9]   (default: E1 to E8; FQ_THREADS=N sets the emulator threads, default 4;
#        FQ_BIN=bin/fqgpu tests the GPU program instead of the emulator, on a rented card; E9 also reads FQ_E9_WIDTH
#        (default 1e10 as a number, 10000000000) and FQ_REF_THREADS (threads of fqfamily_cpu, default FQ_THREADS))
# Every gate prints "VERDICT En: PASS|FAIL ..." and appends it to runs/gates_<UTC time>/verdicts.txt; the last line
# of the script is a RESULT line. Outputs stay small (journals, hits files, logs), residue listings longer than the
# 2000-prime list are compared through pipes, never written.
# Verification discipline: every comparison exact; positive controls must FAIL for their stated reason.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
EMU=$(readlink -f "${FQ_BIN:-$ROOT/bin/fqgpu_emu}")   # FQ_BIN=bin/fqgpu: the GPU program on a card
CPU=$ROOT/bin/fqfamily_cpu
S=$ROOT/scripts
TH=${FQ_THREADS:-4}
GATES=${*:-E1 E2 E3 E4 E5 E6 E7 E8}
# Output root (rows add-on, PLAN_ROWS_V2 erratum B3-3, 2026-12-12): FQ_OUT=DIR writes the gate folder
# gates_<UTC time>/ under DIR instead of runs/, FQ_OUT_DIR=DIR reuses one gate folder across invocations (so that a
# round can be split into runs of under 30 minutes and E3 / E5 find E2's journals). Default: runs/ as before.
OUT=${FQ_OUT_DIR:-${FQ_OUT:-$ROOT/runs}/gates_$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"
cd "$OUT"
echo "gates $GATES in $OUT, threads $TH, program $EMU $(sha256sum "$EMU" | cut -c1-16), cpu $(sha256sum "$CPU" | cut -c1-16)"

check_disk() {
    mkdir -p "$OUT" && cd "$OUT"   # the output root may be moved away between gates
    local avail
    avail=$(df --output=avail -k "$OUT" 2>/dev/null | tail -1)
    [ -z "$avail" ] && avail=$(df --output=avail -k . | tail -1)
    if [ "$avail" -lt 5242880 ]; then echo "STOP: under 5 GB free on the disk of $OUT ($avail kB)"; exit 9; fi
}
NPASS=0
NFAIL=0
verdict() {   # verdict GATE PASS|FAIL text
    echo "VERDICT $1: $2 $3" | tee -a verdicts.txt
    if [ "$2" = PASS ]; then NPASS=$((NPASS + 1)); else NFAIL=$((NFAIL + 1)); fi
}
result_of() { grep '^RESULT:' "$1" | tail -1; }
passed() { grep -q '^RESULT: PASS' "$1"; }
# Rows add-on (PLAN_ROWS_V2 gate R4, 2026-12-12): FQ_ROWS=SPEC runs the search gates with --rows SPEC (records in
# <journal>.records, the program's default), and the checker calls of E3, E4, E7, E8 then also check the records
# with --records <journal>.records --rows-require SPEC. E6 uses --rows ${FQ_ROWS_E6:-T} (45 entries, it carries the
# cross-check of the family hits with the T<k> records) and its own expected outcomes, its checker calls pass
# --records. E1 (list, residues) never takes rows, E5 is covered with rows by gate R9. Without FQ_ROWS nothing changes.
ROWSOPT=${FQ_ROWS:+--rows $FQ_ROWS}
rows_check() {   # extra checker arguments for the journal $1 when rows are on
    [ -n "${FQ_ROWS:-}" ] && echo "--records $1.records --rows-require $FQ_ROWS"
}
emu_search() { "$EMU" search --threads "$TH" --progress-s 60 $ROWSOPT "$@"; }
cpu_search() { "$CPU" search --threads "$TH" --seg-kb 512 --progress-s 60 "$@"; }

need_brute() {
    if [ ! -f brute_1e7.txt ]; then python3 "$S/brute_force.py" 1e7 --jobs "$TH" > brute_1e7.txt; fi
}

# ------------------------------------------------------------------------------------------------ E1 residues
gate_E1() {
    check_disk
    python3 "$S/gen_primes.py" 2000 20261210 e1_primes.txt
    "$EMU" list --threads "$TH" < e1_primes.txt > e1_emu.txt
    "$CPU" list < e1_primes.txt > e1_cpu.txt
    python3 "$S/compare_residues.py" e1_primes.txt e1_emu.txt e1_cpu.txt > e1_compare.txt
    local ok=1 msg
    msg="list: $(result_of e1_compare.txt | cut -c1-160)"
    passed e1_compare.txt || ok=0
    # residues mode (sieve path): identical listing and checksums to fqfamily on three ranges, through pipes
    for r in "0 100000" "1000000000000 1000001000000" "1152921504605846976 1152921504606846976"; do
        set -- $r
        local h1 h2
        h1=$("$EMU" residues --threads "$TH" --lo "$1" --hi "$2" 2> e1_res_emu_$1.err | sha256sum | cut -c1-64)
        h2=$("$CPU" residues --lo "$1" --hi "$2" 2> e1_res_cpu_$1.err | sha256sum | cut -c1-64)
        local n
        n=$("$EMU" residues --threads "$TH" --lo "$1" --hi "$2" 2>/dev/null | wc -l)
        if [ "$h1" = "$h2" ] && diff -q e1_res_emu_$1.err e1_res_cpu_$1.err > /dev/null; then
            msg="$msg; residues [$1, $2): $n lines and checksums identical to fqfamily"
        else
            msg="$msg; residues [$1, $2): DIFFERENT from fqfamily"
            ok=0
        fi
    done
    [ $ok = 1 ] && verdict E1 PASS "$msg" || verdict E1 FAIL "$msg"
}

# ------------------------------------------------------------------------------------------------ E2 journal identity
gate_E2() {
    check_disk
    local ok=1 msg=""
    emu_search --lo 0 --hi 1e8 --interval 1e7 --journal e2a_emu.journal --hits e2a_emu.hits > e2a_emu.log
    cpu_search --lo 0 --hi 1e8 --interval 1e7 --journal e2a_cpu.journal --hits e2a_cpu.hits > e2a_cpu.log
    python3 "$S/compare_journals.py" e2a_emu.journal e2a_cpu.journal --same-intervals > e2a_compare.txt
    passed e2a_compare.txt || ok=0
    msg="[0, 10^8): $(result_of e2a_compare.txt | cut -c1-60) ... $(grep -o 'every interval identical.*' e2a_compare.txt)"
    local A=99999900000000 B=100000000000000
    emu_search --lo $A --hi $B --interval 1e7 --journal e2b_emu.journal --hits e2b_emu.hits > e2b_emu.log
    cpu_search --lo $A --hi $B --interval 1e7 --journal e2b_cpu.journal --hits e2b_cpu.hits > e2b_cpu.log
    python3 "$S/compare_journals.py" e2b_emu.journal e2b_cpu.journal --same-intervals > e2b_compare.txt
    passed e2b_compare.txt || ok=0
    msg="$msg; [10^14 - 10^8, 10^14): $(result_of e2b_compare.txt | grep -o '[0-9]* intervals of')... $(grep -o '[0-9]* primes, hits [^,]*' e2b_compare.txt | head -1)"
    msg="$msg; emulator rate $(grep -o '([0-9]* primes/s)' e2a_emu.log) at 10^8, $(grep -o '([0-9]* primes/s)' e2b_emu.log) at 10^14"
    [ $ok = 1 ] && verdict E2 PASS "$msg" || verdict E2 FAIL "$msg"
}

# ------------------------------------------------------------------------------------------------ E3 the checker
gate_E3() {
    check_disk
    [ -f e2a_emu.journal ] || gate_E2
    need_brute
    local ok=1
    python3 "$S/check_journal.py" --journal e2a_emu.journal --hits e2a_emu.hits --hi 1e8 --brute brute_1e7.txt \
        --recompute $(python3 "$S/journal_starts.py" e2a_emu.journal) --jobs "$TH" $(rows_check e2a_emu.journal) > e3a_check.txt
    passed e3a_check.txt || ok=0
    python3 "$S/check_journal.py" --journal e2b_emu.journal --hits e2b_emu.hits --lo 99999900000000 --hi 1e14 \
        --recompute $(python3 "$S/journal_starts.py" e2b_emu.journal) --jobs "$TH" $(rows_check e2b_emu.journal) > e3b_check.txt
    passed e3b_check.txt || ok=0
    local na nb
    na=$(grep -c 'IDENTICAL to the journal line' e3a_check.txt)
    nb=$(grep -c 'IDENTICAL to the journal line' e3b_check.txt)
    local msg="[0, 10^8): $(result_of e3a_check.txt | cut -c1-150), $na of 10 lines recomputed identical, brute force to 10^7: $(grep -o 'EXACTLY these' e3a_check.txt); [10^14 - 10^8, 10^14): $(result_of e3b_check.txt | cut -c1-150), $nb of 10 lines recomputed identical"
    if [ -n "${FQ_ROWS:-}" ]; then
        local ra rb
        ra=$(grep -c "IDENTICAL to the line's records" e3a_check.txt)
        rb=$(grep -c "IDENTICAL to the line's records" e3b_check.txt)
        msg="$msg; rows $FQ_ROWS: records checked by the definition, $ra + $rb of 20 lines' records recomputed identical, $(grep -o 'rows required[^;]*' e3a_check.txt | head -1)"
        [ "$ra" = 10 ] && [ "$rb" = 10 ] || ok=0
    fi
    [ $ok = 1 ] && verdict E3 PASS "$msg" || verdict E3 FAIL "$msg"
}

# ------------------------------------------------------------------------------------------------ E4 rediscovery
gate_E4() {
    check_disk
    local ok=1 msg=""
    for ck in 36810363184579:9 332698495781:9 8918351831:7 1016476523:7 259933847:6 7445287:8; do
        local c=${ck%%:*} k=${ck##*:}
        local lo=$((c - 500000)) hi=$((c + 500000))
        emu_search --lo $lo --hi $hi --interval 1000000 --journal e4_$c.journal --hits e4_$c.hits > e4_${c}_emu.log
        cpu_search --lo $lo --hi $hi --interval 1000000 --journal e4_${c}_cpu.journal --hits e4_${c}_cpu.hits > e4_${c}_cpu.log
        python3 "$S/compare_journals.py" e4_$c.journal e4_${c}_cpu.journal --same-intervals > e4_${c}_compare.txt
        python3 "$S/check_journal.py" --journal e4_$c.journal --hits e4_$c.hits --lo $lo --hi $hi --recompute $lo \
            --jobs "$TH" $(rows_check e4_$c.journal) > e4_${c}_check.txt
        local found=0
        grep -q "^HIT k=$k p=$c " e4_$c.hits && grep -q "\"h$k\":\[[0-9,]*$c" e4_$c.journal && found=1
        if [ -n "${FQ_ROWS:-}" ]; then   # rows on: the rows of the line recomputed, and T<k> at +1 when selected
            grep -q "IDENTICAL to the line's records" e4_${c}_check.txt || found=0
            if [ "$FQ_ROWS" = all ] || [ "$FQ_ROWS" = T ]; then
                grep -q "^NEAR p=$c row=T$k L=1000 v=1 exact=1 " e4_$c.journal.records || found=0
            fi
        fi
        if [ $found = 1 ] && passed e4_${c}_compare.txt && passed e4_${c}_check.txt \
            && grep -q 'IDENTICAL to the journal line' e4_${c}_check.txt; then
            msg="$msg k=$k p=$c found, line = fqfamily = recompute;"
        else
            msg="$msg k=$k p=$c FAILED (found=$found);"
            ok=0
        fi
    done
    [ $ok = 1 ] && verdict E4 PASS "$msg" || verdict E4 FAIL "$msg"
}

# ------------------------------------------------------------------------------------------------ E5 masks
gate_E5() {
    check_disk
    [ -f e2a_emu.journal ] || gate_E2
    local ok=1 msg=""
    for bs in 2 3 23; do
        emu_search --lo 0 --hi 1e8 --interval 1e7 --bases $bs --journal e5_b$bs.journal --hits e5_b$bs.hits > e5_b$bs.log
        python3 "$S/compare_journals.py" e5_b$bs.journal e2a_emu.journal --same-intervals > e5_b${bs}_compare.txt
        local ks
        case $bs in 2) ks=2,4,8 ;; 3) ks=3,9 ;; 23) ks=2,3,4,6,8,9 ;; esac
        python3 "$S/check_journal.py" --journal e5_b$bs.journal --hits e5_b$bs.hits --hi 1e8 --ks $ks \
            --recompute 0 90000000 --jobs "$TH" > e5_b${bs}_check.txt
        local nolines
        nolines=$(grep -c 'no line covers it' e5_b${bs}_check.txt)
        if passed e5_b${bs}_compare.txt && passed e5_b${bs}_check.txt && [ "$nolines" = $((9 - $(echo $ks | tr ',' '\n' | wc -l))) ]; then
            msg="$msg bases $bs: k $ks hits and rs of the bases on identical to the full run, other k uncovered ($nolines), $(grep -o '([0-9]* primes/s)' e5_b$bs.log);"
        else
            msg="$msg bases $bs: FAILED;"
            ok=0
        fi
    done
    msg="$msg full run $(grep -o '([0-9]* primes/s)' e2a_emu.log)"
    # a full line covers a bases-2 run: resume of a bases-2 run over the full journal has nothing to do
    cp e2a_emu.journal e5_full_copy.journal
    "$EMU" search --lo 0 --hi 1e8 --interval 1e7 --bases 2 --journal e5_full_copy.journal --hits e5_x.hits --plan-only > e5_plan.log
    if grep -q 'todo=0' e5_plan.log; then msg="$msg; full lines count as coverage for a bases-2 resume"; else ok=0; msg="$msg; bases-2 resume over full lines FAILED"; fi
    [ $ok = 1 ] && verdict E5 PASS "$msg" || verdict E5 FAIL "$msg"
}

# ------------------------------------------------------------------------------------------------ E6 positive controls
gate_E6() {
    check_disk
    need_brute
    local ok=1 msg="" save=$ROWSOPT
    # rows on (gate R4): every control runs with --rows ${FQ_ROWS_E6:-T}, the checker calls read the records file, and
    # the outcomes are those of the table of PLAN_ROWS_V2 section 8 R4
    [ -n "${FQ_ROWS:-}" ] && ROWSOPT="--rows ${FQ_ROWS_E6:-T}"
    e6rec() { [ -n "${FQ_ROWS:-}" ] && echo "--records $1.records"; }
    # (a) residue corrupted at one prime: the recomputation differs (rows on: the residue guard fires, exit 5)
    emu_search --lo 0 --hi 1e7 --interval 1e7 --fault-kind residue --fault-p 1000003 --fault-base 3 \
        --journal e6a.journal --hits e6a.hits > e6a.log
    local rca=$?
    python3 "$S/check_journal.py" --journal e6a.journal --hi 1e7 --accept-fault-lines --recompute 0 $(e6rec e6a.journal) > e6a_check.txt
    if [ -z "${FQ_ROWS:-}" ]; then
        if ! passed e6a_check.txt && grep -q 'recompute of \[0, 10000000) bases 2357 differs' e6a_check.txt; then
            msg="$msg residue: checker FAILS (recompute differs);"; else msg="$msg residue: NOT caught;"; ok=0; fi
    else
        if [ $rca = 5 ] && grep -q '^STOP residue guard: 1 prime(s) in \[0, 10000000) gave t_b >= p (first p=1000003)' e6a.log \
            && grep -q '"rbad":1,' e6a.journal && grep -q '"status":"mismatch"' e6a.journal \
            && ! passed e6a_check.txt && grep -q 'status mismatch' e6a_check.txt; then
            msg="$msg residue: the residue guard fires (exit 5, rbad 1, first p=1000003), line status mismatch, the checker refuses it;"
        else msg="$msg residue: guard NOT as expected (exit $rca);"; ok=0; fi
    fi
    # (b) dropped sieve segment: pi(10^7) differs (rows on: the journal counts agree with the records file)
    emu_search --lo 0 --hi 1e7 --interval 1e7 --fault-kind dropseg --fault-p 5000011 \
        --journal e6b.journal --hits e6b.hits > e6b.log
    python3 "$S/check_journal.py" --journal e6b.journal --hi 1e7 --accept-fault-lines $(e6rec e6b.journal) > e6b_check.txt
    if ! passed e6b_check.txt && grep -q 'prime count differs from pi(10^n) at \[10000000\]' e6b_check.txt \
        && ! grep -q 'records file and journal disagree' e6b_check.txt; then
        msg="$msg dropseg: checker FAILS (pi(10^7) differs);"; else msg="$msg dropseg: NOT caught;"; ok=0; fi
    # (c) dropped k: the brute-force comparison differs (rows on: also h6 against the T6 records at v = +1)
    emu_search --lo 0 --hi 1e7 --interval 1e7 --fault-kind dropk --fault-k 6 \
        --journal e6c.journal --hits e6c.hits > e6c.log
    python3 "$S/check_journal.py" --journal e6c.journal --hi 1e7 --accept-fault-lines --brute brute_1e7.txt $(e6rec e6c.journal) > e6c_check.txt
    if ! passed e6c_check.txt && grep -q 'journal hits differ from the brute force below 10000000' e6c_check.txt \
        && { [ -z "${FQ_ROWS:-}" ] || grep -q 'family hits h6 and T6 records at v = +1 differ in \[0, 10000000)' e6c_check.txt; }; then
        msg="$msg dropk 6: checker FAILS (brute force differs$([ -n "${FQ_ROWS:-}" ] && echo ', h6 and the T6 records at +1 differ'));"
    else msg="$msg dropk: NOT caught;"; ok=0; fi
    # (d) false hit planted: the slow re-check rejects it, exit 3, line status mismatch (rows on: records written)
    emu_search --lo 0 --hi 1e7 --interval 1e7 --fault-kind miss --fault-p 1000003 --fault-k 5 \
        --journal e6d.journal --hits e6d.hits > e6d.log
    local rc=$?
    if [ $rc = 3 ] && grep -q '^HIT_REJECTED_BY_SLOW_PATH k=5 p=1000003' e6d.hits && grep -q '"status":"mismatch"' e6d.journal \
        && { [ -z "${FQ_ROWS:-}" ] || [ -s e6d.journal.records ]; }; then
        msg="$msg false hit: exit 3, HIT_REJECTED_BY_SLOW_PATH, line status mismatch$([ -n "${FQ_ROWS:-}" ] && echo ', records written');"
    else msg="$msg false hit: rc=$rc NOT caught;"; ok=0; fi
    # (e) a true hit hidden: brute force differs (rows on: also h2 against the T2 records at v = +1)
    emu_search --lo 0 --hi 1e7 --interval 1e7 --fault-kind miss --fault-p 45827 --fault-k 2 \
        --journal e6e.journal --hits e6e.hits > e6e.log
    python3 "$S/check_journal.py" --journal e6e.journal --hi 1e7 --accept-fault-lines --brute brute_1e7.txt $(e6rec e6e.journal) > e6e_check.txt
    if ! passed e6e_check.txt && grep -q 'journal hits differ from the brute force' e6e_check.txt \
        && { [ -z "${FQ_ROWS:-}" ] || grep -q 'family hits h2 and T2 records at v = +1 differ in \[0, 10000000)' e6e_check.txt; }; then
        msg="$msg hidden hit 45827: checker FAILS (brute force differs$([ -n "${FQ_ROWS:-}" ] && echo ', h2 and the T2 records at +1 differ'));"
    else msg="$msg hidden hit: NOT caught;"; ok=0; fi
    # (f) fault lines are never coverage: the checker refuses them, a clean resume recomputes their interval
    python3 "$S/check_journal.py" --journal e6a.journal --hi 1e7 $(e6rec e6a.journal) > e6f_check.txt
    cp e6a.journal e6f_resume.journal
    "$EMU" search --lo 0 --hi 1e7 --interval 1e7 --journal e6f_resume.journal --hits e6f.hits $ROWSOPT --plan-only > e6f_plan.log
    if ! passed e6f_check.txt && grep -q 'fault 1' e6f_check.txt && grep -q 'ignored=1' e6f_plan.log && grep -q 'todo=1' e6f_plan.log; then
        msg="$msg fault lines: refused by the checker and ignored by resume (todo=1);"; else msg="$msg fault lines: ACCEPTED somewhere;"; ok=0; fi
    # (g) lo > 0: a dropped segment in [10^6, 10^7) checked with --lo 1e6 must fail on
    # pi(10^7) - pi(10^6), and (h) the same range without a fault passes that check (rows on: with the records)
    emu_search --lo 1e6 --hi 1e7 --interval 1e6 --fault-kind dropseg --fault-p 5000011 \
        --journal e6g.journal --hits e6g.hits > e6g.log
    python3 "$S/check_journal.py" --journal e6g.journal --lo 1e6 --hi 1e7 --accept-fault-lines $(e6rec e6g.journal) > e6g_check.txt
    emu_search --lo 1e6 --hi 1e7 --interval 1e6 --journal e6h.journal --hits e6h.hits > e6h.log
    python3 "$S/check_journal.py" --journal e6h.journal --hits e6h.hits --lo 1e6 --hi 1e7 \
        $([ -n "${FQ_ROWS:-}" ] && echo "--records e6h.journal.records --rows-require ${FQ_ROWS_E6:-T}") > e6h_check.txt
    if ! passed e6g_check.txt && grep -q 'prime count differs from pi(10^n) at \[10000000\]' e6g_check.txt \
        && passed e6h_check.txt && grep -q "pi(10^n) - pi(lo) checked at \['10^7'\]: equal" e6h_check.txt; then
        msg="$msg dropseg at lo = 10^6: checker FAILS (pi(10^7) - pi(10^6) differs), the clean run passes that check$([ -n "${FQ_ROWS:-}" ] && echo " (with its records, --rows-require ${FQ_ROWS_E6:-T})")"
    else msg="$msg dropseg at lo = 10^6: NOT caught"; ok=0; fi
    ROWSOPT=$save
    [ -n "${FQ_ROWS:-}" ] && msg="(rows on: --rows ${FQ_ROWS_E6:-T}) $msg"
    [ $ok = 1 ] && verdict E6 PASS "$msg" || verdict E6 FAIL "$msg"
}

# ------------------------------------------------------------------------------------------------ E7 resume
gate_E7() {
    check_disk
    local ok=1 msg="" A=1000000000000 B=1001200000000
    # killed run: SIGKILL after 25 s (FQ_E7_KILL_S, 2026-12-12: an emulator on 2 threads needs about 26 s per line of
    # 10^8 at 10^12, so it sets about 70 to kill between the first and the last of the 12 lines), then resumed
    timeout -s KILL "${FQ_E7_KILL_S:-25}" "$EMU" search --threads "$TH" --lo $A --hi $B --interval 1e8 --journal e7_resumed.journal \
        --hits e7_resumed.hits --progress-s 5 $ROWSOPT > e7_part1.log
    local rc1=$?
    local n1
    n1=$(grep -c '"status":"done"' e7_resumed.journal)
    emu_search --lo $A --hi $B --interval 1e8 --journal e7_resumed.journal --hits e7_resumed.hits > e7_part2.log
    local rc2=$?
    emu_search --lo $A --hi $B --interval 1e8 --journal e7_full.journal --hits e7_full.hits > e7_full.log
    python3 "$S/compare_journals.py" e7_resumed.journal e7_full.journal --same-intervals > e7_compare.txt
    python3 "$S/compare_journals.py" e7_full.journal e7_resumed.journal --same-intervals > e7_compare_rev.txt
    python3 "$S/check_journal.py" --journal e7_resumed.journal --hits e7_resumed.hits --lo $A --hi $B $(rows_check e7_resumed.journal) > e7_check.txt
    local rowsok=1
    if [ -n "${FQ_ROWS:-}" ]; then   # rows on: the resumed records = the uninterrupted run's, no orphan record
        python3 "$S/compare_records.py" e7_full.journal.records e7_resumed.journal.records > e7_records_compare.txt 2>&1
        passed e7_records_compare.txt && ! grep -q 'WARNING orphan' e7_check.txt || rowsok=0
    fi
    if [ $rc1 = 137 ] && [ "$n1" -gt 0 ] && [ "$n1" -lt 12 ] && [ $rc2 = 0 ] && passed e7_compare.txt && passed e7_compare_rev.txt && passed e7_check.txt && [ $rowsok = 1 ]; then
        msg="killed (exit 137) after $n1 of 12 lines, resume: $(grep -o 'todo=[0-9]*' e7_part2.log), union identical to the uninterrupted run (12 intervals, both directions), checker PASS"
        [ -n "${FQ_ROWS:-}" ] && msg="$msg; rows $FQ_ROWS: records of the resumed run = the uninterrupted run's ($(result_of e7_records_compare.txt | grep -o 'first: [0-9]* records')), 0 orphans"
    else
        msg="rc1=$rc1 n1=$n1 rc2=$rc2 rows=$rowsok FAILED"; ok=0
    fi
    # torn last line: repaired by a newline, stays malformed, its range is not coverage (rows on: the records file
    # is copied with the journal, PLAN_ROWS_V2 remark)
    cp e7_full.journal e7_torn.journal
    [ -n "${FQ_ROWS:-}" ] && cp e7_full.journal.records e7_torn.journal.records
    printf '{"a":1001200000000,"b":1001300000000,"primes":36' >> e7_torn.journal
    emu_search --lo $A --hi 1001300000000 --interval 1e8 --journal e7_torn.journal --hits e7_torn.hits > e7_torn.log
    python3 "$S/check_journal.py" --journal e7_torn.journal --lo $A --hi 1001300000000 $(rows_check e7_torn.journal) > e7_torn_check.txt
    if grep -q '^REPAIR' e7_torn.log && grep -q 'malformed=1' e7_torn.log && grep -q 'todo=1' e7_torn.log \
        && grep -q '1 malformed' e7_torn_check.txt && grep -q 'k=2  13 lines' e7_torn_check.txt \
        && { [ -z "${FQ_ROWS:-}" ] || grep -q 'rows required.*: 217 entries, 0 incomplete\|rows required.*, 0 incomplete' e7_torn_check.txt; }; then
        msg="$msg; torn line: REPAIR, malformed=1, its interval recomputed, the checker counts it malformed (FAIL by design) and the 13 good lines tile"
    else
        msg="$msg; torn line test FAILED"; ok=0
    fi
    # lock: a second process on the same journal is refused with exit 2
    ( flock -n e7_full.journal.lock sleep 5 ) &
    sleep 1
    "$EMU" search --lo $A --hi $B --interval 1e8 --journal e7_full.journal --hits e7_lock.hits $ROWSOPT > e7_lock.log 2>&1
    local rc3=$?
    wait
    if [ $rc3 = 2 ] && grep -q 'is locked' e7_lock.log; then msg="$msg; locked journal refused (exit 2)"; else msg="$msg; lock FAILED rc=$rc3"; ok=0; fi
    [ $ok = 1 ] && verdict E7 PASS "$msg" || verdict E7 FAIL "$msg"
}

# ------------------------------------------------------------------------------------------------ E8 limits
gate_E8() {
    check_disk
    local ok=1 msg=""
    "$EMU" search --lo 0 --hi 1152921504606846977 --journal e8_x.journal --hits e8_x.hits $ROWSOPT > e8_refuse.log 2>&1
    local r1=$?
    "$EMU" residues --lo 0 --hi 2^61 > /dev/null 2> e8_refuse2.log
    local r2=$?
    if [ $r1 = 2 ] && [ $r2 = 2 ] && grep -q '2^60' e8_refuse.log; then msg="B = 2^60 + 1 refused (exit 2) in search and residues;"; else msg="refusal FAILED ($r1 $r2);"; ok=0; fi
    # list: p <= 7 and p >= 2^60 (host slow path) against Python pow and fqfamily
    python3 "$S/gen_primes.py" 40 7 e8_list.txt --edge-only-high > /dev/null
    "$EMU" list < e8_list.txt > e8_list_emu.txt
    "$CPU" list < e8_list.txt > e8_list_cpu.txt
    python3 "$S/compare_residues.py" e8_list.txt e8_list_emu.txt e8_list_cpu.txt > e8_list_compare.txt
    if passed e8_list_compare.txt; then msg="$msg list p in {2,3,5,7} and 31 primes in [2^60, 2^63) equal to Python pow and fqfamily;"; else msg="$msg list high FAILED;"; ok=0; fi
    # tiny intervals around the host / device boundary and an interval containing 2
    python3 "$S/brute_force.py" 1000 > e8_brute_1000.txt
    local tiny_ok=1 tiny_primes=""
    for iv in "0 100" "2 3" "0 11" "8 11" "11 12" "0 1000"; do
        set -- $iv
        local J=e8_t_$1_$2
        emu_search --lo $1 --hi $2 --interval 1e9 --journal $J.journal --hits $J.hits > $J.log
        cpu_search --lo $1 --hi $2 --interval 1e9 --journal ${J}_cpu.journal --hits ${J}_cpu.hits > ${J}_cpu.log
        python3 "$S/compare_journals.py" $J.journal ${J}_cpu.journal --same-intervals > ${J}_compare.txt
        local extra=""
        [ "$1 $2" = "0 1000" ] && extra="--brute e8_brute_1000.txt"
        python3 "$S/check_journal.py" --journal $J.journal --hits $J.hits --lo $1 --hi $2 --recompute $1 $extra $(rows_check $J.journal) > ${J}_check.txt 2>&1
        if passed ${J}_compare.txt && passed ${J}_check.txt && grep -q 'IDENTICAL to the journal line' ${J}_check.txt; then
            tiny_primes="$tiny_primes [$1,$2):$(grep -o '"primes":[0-9]*' $J.journal | cut -d: -f2)"
        else tiny_ok=0; tiny_primes="$tiny_primes [$1,$2):FAILED"; fi
    done
    grep -q 'EXACTLY these' e8_t_0_1000_check.txt || tiny_ok=0
    if [ $tiny_ok = 1 ]; then
        msg="$msg tiny intervals identical to fqfamily and recomputed (primes$tiny_primes), hits below 1000 = brute force;"
    else msg="$msg tiny intervals FAILED ($tiny_primes);"; ok=0; fi
    # top of the device range: [2^60 - 10^6, 2^60)
    local A=1152921504605846976 B=1152921504606846976
    emu_search --lo $A --hi $B --interval 1e6 --journal e8_top.journal --hits e8_top.hits > e8_top.log
    cpu_search --lo $A --hi $B --interval 1e6 --journal e8_top_cpu.journal --hits e8_top_cpu.hits > e8_top_cpu.log
    python3 "$S/compare_journals.py" e8_top.journal e8_top_cpu.journal --same-intervals > e8_top_compare.txt
    python3 "$S/check_journal.py" --journal e8_top.journal --lo $A --hi $B --recompute-mr $A --jobs "$TH" $(rows_check e8_top.journal) > e8_top_check.txt
    if passed e8_top_compare.txt && passed e8_top_check.txt; then
        msg="$msg [2^60 - 10^6, 2^60): identical to fqfamily, recomputed by Miller-Rabin ($(grep -o '"primes":[0-9]*' e8_top.journal))"
    else msg="$msg top of range FAILED"; ok=0; fi
    [ $ok = 1 ] && verdict E8 PASS "$msg" || verdict E8 FAIL "$msg"
}

# ------------------------------------------------------------------------------------------------ E9 production shape
# Card gate, not in the default list: (a) one interval of FQ_E9_WIDTH (default 10^10) at
# 10^14, several chunks and batches of the GPU defaults, against fqfamily_cpu (FQ_REF_THREADS threads, its lines of
# width / threads summed by compare_journals --merge); (b) gate E2's two ranges again with --chunk-log2 16
# --batch-chunks 3 --seg-kb 1 (many batches, chunks and segments per interval) against fqfamily_cpu.
gate_E9() {
    check_disk
    local ok=1 msg="" A=100000000000000 W=${FQ_E9_WIDTH:-10000000000} RT=${FQ_REF_THREADS:-$TH}
    local B=$((A + W)) L=$(( (W + RT - 1) / RT ))
    emu_search --lo $A --hi $B --interval $W --journal e9a.journal --hits e9a.hits > e9a.log
    "$CPU" search --threads "$RT" --seg-kb 512 --progress-s 60 --lo $A --hi $B --interval $L \
        --journal e9a_cpu.journal --hits e9a_cpu.hits > e9a_cpu.log
    python3 "$S/compare_journals.py" e9a.journal e9a_cpu.journal --merge > e9a_compare.txt
    if passed e9a_compare.txt; then
        msg="[10^14, 10^14 + $W) in one line: identical to fqfamily ($(grep -o '[0-9]* primes, hits [^,]*' e9a_compare.txt | head -1), $(grep -o '([0-9]* primes/s)' e9a.log));"
    else msg="[10^14, 10^14 + $W): DIFFERENT from fqfamily;"; ok=0; fi
    local KN="--chunk-log2 16 --batch-chunks 3 --seg-kb 1"
    for r in "0 100000000 e2a" "99999900000000 100000000000000 e2b"; do
        set -- $r
        emu_search --lo $1 --hi $2 --interval 1e7 $KN --journal e9_$3.journal --hits e9_$3.hits > e9_$3.log
        [ -f $3_cpu.journal ] || cpu_search --lo $1 --hi $2 --interval 1e7 --journal $3_cpu.journal --hits $3_cpu.hits > $3_cpu.log
        python3 "$S/compare_journals.py" e9_$3.journal $3_cpu.journal --same-intervals > e9_$3_compare.txt
        if passed e9_$3_compare.txt; then msg="$msg [$1, $2) with $KN: identical to fqfamily;"
        else msg="$msg [$1, $2) with $KN: DIFFERENT;"; ok=0; fi
    done
    [ $ok = 1 ] && verdict E9 PASS "$msg" || verdict E9 FAIL "$msg"
}

for g in $GATES; do
    t0=$(date +%s)
    echo "=== $g start $(date -u +%H:%M:%SZ)"
    "gate_$g"
    echo "=== $g done in $(( $(date +%s) - t0 )) s"
done
du -sh "$OUT" | sed 's/^/disk used by this gate run: /'
echo "RESULT: $([ $NFAIL = 0 ] && echo PASS || echo FAIL). $NPASS gates passed, $NFAIL failed ($GATES), verdicts in $OUT/verdicts.txt"
[ $NFAIL = 0 ]

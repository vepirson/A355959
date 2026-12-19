#!/bin/bash
# gates_rows.sh - gates of the rows add-on (PLAN_ROWS_V2 section 8) on the CPU emulator (bin/fqgpu_emu), or on a card
# with FQ_BIN=bin/fqgpu:
#   R-gen  the table (generator check, the brute force's own entry set, the spec parser's self-test)
#   R0     the device mathematics at the window edges, the filter contract, the true residues against the definition,
#          the modes, the guard and the faults (rowtest mode), with a red arm (T margin 0)
#   R0b    the reciprocal F0 against the division for every p_h in [2^31, 2^32)
#   R1     every record below 10^7 equal to the brute force by the definitions, the checker with everything on
#   R2     the known exact values above 10^6 (scripts/rows_known_terms.txt) re-found
#   R3     planted record faults and edits, a-f, each failing for its stated reason
#   R4     the frozen gates E1..E8 with rows off, and E2 E3 E4 E6 E7 E8 with --rows all (gates_emu.sh, FQ_ROWS)
#   R5     family lines byte-identical to the frozen build with rows off and on
#   R6     record counts on [10^9, 10^10) against the heuristic (about 25 minutes on 4 threads)
#   R7     the three filter modes above 2^32 and at 2^60, rxp per mode, the rowmargin red arm
#   R9     the selection language: parsers, restriction, coverage per entry, resume, red arms a-f
#   P3S    a smoke of the integration that is not a plan gate (refusals, guards, resume cases, torn records file,
#          host-thread independence, the filter modes on a short range)
# R8 is the card session (README.md, section "The card", and certificate/).
# Usage: bash scripts/gates_rows.sh [GATE ...]   (default: R-gen R0 R0b R1 R2 R3 R5 R7 R9 P3S, the gates of under 15
#        minutes; R4 and R6 run when named)
#   FQ_THREADS=N   emulator threads (default 4)
#   FQ_OUT=DIR     output root: the gate folder gates_rows_<UTC time>/ is made under DIR (default runs/, any folder
#                  outside the repository is fine), FQ_OUT_DIR=DIR reuses one folder
#   FQ_R0_ARGS     extra arguments of the R0 rowtest (default "--per-prime 64 --fp-samples 2000000")
#   FQ_BRUTE_ROWS  the output of "brute_rows.py 1e7" (gates R1, R3; default brute_rows_1e7.txt in the gate folder,
#                  made there with brute_rows.py when missing, about 6 minutes on 2 processes, 20 MB)
#   FQ_BRUTE       the output of "brute_force.py 1e7" (gate R1; default brute_1e7.txt made in the gate folder, 25 s)
#   FQ_R4_OFF, FQ_R4_ON   the E gates gate R4 runs now with rows off / on (default all, "-" none; the verdict reads
#                  the subfolders r4_off/ and r4_on/, so a round can be split into runs of under 30 minutes)
# Every gate prints "VERDICT <gate>: PASS|FAIL ..." and appends it to verdicts.txt in the gate folder, the last line is a
# RESULT line. Listings are written once per gate, summary lines only (the rowtest mode prints no per-case lines).
# Verification discipline: every comparison exact; positive controls must FAIL (or fire) for their stated reason.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
EMU=$(readlink -f "${FQ_BIN:-$ROOT/bin/fqgpu_emu}")
S=$ROOT/scripts
TH=${FQ_THREADS:-4}
GATES=${*:-R-gen R0 R0b R1 R2 R3 R5 R7 R9 P3S}
OUT=${FQ_OUT_DIR:-${FQ_OUT:-$ROOT/runs}/gates_rows_$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"
cd "$OUT"
echo "gates $GATES in $OUT, threads $TH, program $EMU $(sha256sum "$EMU" | cut -c1-16)"

check_disk() {
    mkdir -p "$OUT" && cd "$OUT"
    local avail
    avail=$(df --output=avail -k "$OUT" 2>/dev/null | tail -1)
    [ -z "$avail" ] && avail=$(df --output=avail -k . | tail -1)
    if [ "$avail" -lt 5242880 ]; then echo "STOP: under 5 GB free on the disk of $OUT ($avail kB)"; exit 9; fi
}
NPASS=0
NFAIL=0
verdict() {
    echo "VERDICT $1: $2 $3" | tee -a verdicts.txt
    if [ "$2" = PASS ]; then NPASS=$((NPASS + 1)); else NFAIL=$((NFAIL + 1)); fi
}
result_of() { grep '^RESULT:' "$1" | tail -1; }
passed() { grep -q '^RESULT: PASS' "$1"; }

gate_R-gen() {
    check_disk
    python3 "$S/gen_rows.py" --check > rgen_check.txt 2>&1
    python3 "$S/brute_rows.py" --table-only > rgen_brute_table.txt 2>&1
    python3 "$S/rows_spec.py" --selftest > rgen_spec_selftest.txt 2>&1
    local msg="gen_rows --check: $(result_of rgen_check.txt | cut -c1-140); brute_rows --table-only: $(result_of rgen_brute_table.txt | cut -c1-160); rows_spec --selftest: $(result_of rgen_spec_selftest.txt | cut -c1-120)"
    if passed rgen_check.txt && passed rgen_brute_table.txt && passed rgen_spec_selftest.txt; then
        verdict R-gen PASS "$msg"; else verdict R-gen FAIL "$msg"; fi
}

gate_R0() {
    check_disk
    python3 "$S/gen_r0_primes.py" 20261212 > r0_primes.txt 2> r0_primes.log
    "$EMU" rowtest --threads "$TH" --seed 20261212 --edges ${FQ_R0_ARGS:---per-prime 64 --fp-samples 2000000} \
        < r0_primes.txt > r0.txt 2> r0.err
    local rc=$?
    local msg="primes: $(result_of r0_primes.log | cut -c1-120); rowtest exit $rc: $(result_of r0.txt | cut -c1-200); $(grep -o 'Minimum slack.*' r0.txt | cut -c1-260); $(grep '^R0 D rates, all' r0.txt | cut -c1-200)"
    # red arm: the T class margin set to 0 in part A (device and host alike), so window values near the edge must be
    # missed and part A must FAIL for that reason ("in the window but ...")
    "$EMU" rowtest --threads "$TH" --seed 20261212 --edges --red-nomargin 3 --per-prime 0 --fp-samples 0 \
        --contract-random 0 < r0_primes.txt > r0_red.txt 2> r0_red.err
    local rcr=$?
    local red=0
    [ $rcr = 1 ] && grep -q '^RESULT: FAIL' r0_red.txt && grep -q '^R0 A edges: .*none outside: FAIL' r0_red.txt \
        && grep -q 'in the window but generated=' r0_red.txt && red=1
    msg="$msg; red arm (T margin 0): $([ $red = 1 ] && echo 'part A FAILS for missed window values as it must' || echo "NOT caught (exit $rcr)")"
    if [ $rc = 0 ] && passed r0_primes.log && passed r0.txt && [ $red = 1 ]; then verdict R0 PASS "$msg"; else verdict R0 FAIL "$msg"; fi
}

gate_R0b() {
    check_disk
    "$EMU" rowtest --threads "$TH" --rcp-exhaustive > r0b.txt 2> r0b.err
    local rc=$?
    local msg="exit $rc: $(result_of r0b.txt | cut -c1-200); $(grep '^R0b' r0b.txt | grep -o 'largest.*' | cut -c1-120)"
    if [ $rc = 0 ] && passed r0b.txt; then verdict R0b PASS "$msg"; else verdict R0b FAIL "$msg"; fi
}

# ------------------------------------------------------------------------------------------------ P3 gates
FRZ=$(readlink -f "${FQ_BIN_FROZEN:-$ROOT/bin/fqgpu_emu_frozen}")
emu_search() { "$EMU" search --threads "$TH" --progress-s 60 "$@"; }
brute_rows_file() {   # the R1 brute file: FQ_BRUTE_ROWS, else made once in the gate folder
    local f=${FQ_BRUTE_ROWS:-$OUT/brute_rows_1e7.txt}
    if [ ! -s "$f" ]; then python3 "$S/brute_rows.py" 1e7 --jobs "$TH" > "$f" 2> "$OUT/brute_rows_1e7.log"; fi
    echo "$f"
}

# R1: every record of [0, 10^7) with --rows all equals the brute force by the definitions (rule R5f), count 443593
# (W 327986, R 32645, S 15190, T 67772, exact 539), and the checker passes with --rows-require all, the family brute
# force, the rows brute force and the recomputation of two lines (rows included). The brute file's RESULT line must
# report the R5f drop count 100421 (negative control) and the 46 positive controls.
brute_family_file() {   # the family brute force below 10^7: FQ_BRUTE, else made once in the gate folder (about 25 s)
    local f=${FQ_BRUTE:-$OUT/brute_1e7.txt}
    if [ ! -s "$f" ]; then python3 "$S/brute_force.py" 1e7 --jobs "$TH" > "$f"; fi
    echo "$f"
}
gate_R1() {
    check_disk
    local B BF
    B=$(brute_rows_file)
    BF=$(brute_family_file)
    emu_search --rows all --lo 0 --hi 1e7 --interval 1e6 --journal r1.journal --hits r1.hits --records r1.records \
        > r1.log 2> r1.err
    local rc=$?
    python3 "$S/compare_records.py" r1.records "$B" --hi 1e7 > r1_compare.txt 2>&1
    python3 "$S/check_journal.py" --journal r1.journal --hits r1.hits --records r1.records --rows-require all --hi 1e7 \
        --brute "$BF" --brute-rows "$B" --recompute 0 9000000 --jobs "$TH" > r1_check.txt 2>&1
    local want='443593 records (W 327986, R 32645, S 15190, T 67772), exact 539'
    local nl nrh nrc
    nl=$(grep -c '"status":"done"' r1.journal)
    nrh=$(grep -c '^ROWHIT ' r1.log)
    nrc=$(grep -c "IDENTICAL to the line's records" r1_check.txt)
    local bres
    bres=$(grep '^RESULT:' "$B" | tail -1)
    local msg="search exit $rc, $nl done lines, $nrh ROWHIT lines; brute force: $(result_of r1_compare.txt | cut -c1-170); checker: $(result_of r1_check.txt | cut -c1-260); $(grep -o 'the records below [0-9]* are EXACTLY the brute force.s ([0-9]* records)' r1_check.txt); $nrc of 2 lines' rows recomputed identical; brute file: $(echo "$bres" | grep -o 'dropped by R5f [0-9]*'), $(echo "$bres" | grep -o 'positive controls [0-9]* of [0-9]*')"
    if [ $rc = 0 ] && passed r1_compare.txt && passed r1_check.txt && grep -q '^identical: r1.records and' r1_compare.txt \
        && result_of r1_compare.txt | grep -qF "$want" && [ "$nl" = 10 ] && [ "$nrh" = 539 ] && [ "$nrc" = 2 ] \
        && grep -q 'the records below 10000000 are EXACTLY the brute force.s (443593 records)' r1_check.txt \
        && grep -q 'EXACTLY these' r1_check.txt && echo "$bres" | grep -q 'dropped by R5f 100421 ' \
        && echo "$bres" | grep -q 'positive controls 46 of 46 present'; then
        verdict R1 PASS "$msg"; else verdict R1 FAIL "$msg"; fi
}

# R3 a-f: planted record faults and edits on [10^6, 2 * 10^6), each must fail for its stated reason.
gate_R3() {
    check_disk
    local B ok=1 msg rc
    B=$(brute_rows_file)
    emu_search --rows all --lo 1e6 --hi 2e6 --interval 1e6 --journal r3_clean.journal --hits r3_clean.hits \
        --records r3_clean.records > r3_clean.log 2>&1
    rc=$?
    python3 "$S/compare_records.py" r3_clean.records "$B" --lo 1e6 --hi 2e6 > r3_clean_compare.txt 2>&1
    python3 "$S/check_journal.py" --journal r3_clean.journal --hits r3_clean.hits --records r3_clean.records \
        --rows-require all --lo 1e6 --hi 2e6 --brute-rows "$B" --recompute 1000000 --jobs "$TH" > r3_clean_check.txt 2>&1
    if [ $rc = 0 ] && passed r3_clean_compare.txt && result_of r3_clean_compare.txt | grep -q ' 40229 records' \
        && passed r3_clean_check.txt; then
        msg="clean run: 40229 records = brute force, checker PASS (brute force of the rows, recompute);"
    else msg="clean run FAILED (exit $rc, $(result_of r3_clean_compare.txt | cut -c1-120), $(result_of r3_clean_check.txt | cut -c1-200));"; ok=0; fi
    # a) wrong value of W3 at 1006003 (a Wieferich prime to base 3): the host re-check rejects it
    emu_search --rows all --lo 1e6 --hi 2e6 --interval 1e6 --fault-kind rowval --fault-p 1006003 --fault-row W3 \
        --journal r3a.journal --hits r3a.hits --records r3a.records > r3a.log 2>&1
    rc=$?
    if [ $rc = 3 ] && grep -q '^NEAR_REJECTED_BY_SLOW_PATH p=1006003 row=W3 L=65536 v=1 ' r3a.records \
        && grep -q '"rows_mismatch":1,' r3a.journal && grep -q '"status":"mismatch"' r3a.journal \
        && grep -q '"fault":1' r3a.journal && grep -q '^STOP slow-path mismatch of 1 record' r3a.log; then
        msg="$msg a) rowval: exit 3, NEAR_REJECTED_BY_SLOW_PATH p=1006003 row=W3, journal rows_mismatch 1 status mismatch;"
    else msg="$msg a) rowval NOT caught (exit $rc);"; ok=0; fi
    # b) the W3 record at 1006003 suppressed on the device: the checker fails against the brute force of the rows
    #    (naming the record) and on the recomputation of the line
    emu_search --rows all --lo 1e6 --hi 2e6 --interval 1e6 --fault-kind rowmiss --fault-p 1006003 --fault-row W3 \
        --journal r3b.journal --hits r3b.hits --records r3b.records > r3b.log 2>&1
    rc=$?
    python3 "$S/check_journal.py" --journal r3b.journal --hits r3b.hits --records r3b.records --lo 1e6 --hi 2e6 \
        --brute-rows "$B" --accept-fault-lines > r3b_check_brute.txt 2>&1
    python3 "$S/check_journal.py" --journal r3b.journal --hits r3b.hits --records r3b.records --lo 1e6 --hi 2e6 \
        --recompute 1000000 --accept-fault-lines --jobs "$TH" > r3b_check_recompute.txt 2>&1
    if [ $rc = 0 ] && ! passed r3b_check_brute.txt && grep -q 'records differ from the brute force: only in the records none; only in the brute force (1006003, W3, 0)$' r3b_check_brute.txt \
        && ! passed r3b_check_recompute.txt && grep -q 'rows recompute differs for \[1000000, 2000000)' r3b_check_recompute.txt; then
        msg="$msg b) rowmiss: exit 0, the checker FAILS: records differ from the brute force (only in the brute force (1006003, W3, 0)), and rows recompute differs for [1000000, 2000000);"
    else msg="$msg b) rowmiss NOT caught (exit $rc);"; ok=0; fi
    # c) the record lines of 1006003 dropped by the host while the journal counts them
    emu_search --rows all --lo 1e6 --hi 2e6 --interval 1e6 --fault-kind recdrop --fault-p 1006003 \
        --journal r3c.journal --hits r3c.hits --records r3c.records > r3c.log 2>&1
    rc=$?
    python3 "$S/check_journal.py" --journal r3c.journal --hits r3c.hits --records r3c.records --lo 1e6 --hi 2e6 \
        --accept-fault-lines > r3c_check.txt 2>&1
    local rn_clean rn_c
    rn_clean=$(grep -o '"rn":[0-9]*,"rnw":[0-9]*,"rnr":[0-9]*,"rns":[0-9]*,"rnt":[0-9]*,"rnx":[0-9]*,"rcs":[0-9]*' r3_clean.journal)
    rn_c=$(grep -o '"rn":[0-9]*,"rnw":[0-9]*,"rnr":[0-9]*,"rns":[0-9]*,"rnt":[0-9]*,"rnx":[0-9]*,"rcs":[0-9]*' r3c.journal)
    if [ $rc = 0 ] && ! passed r3c_check.txt && grep -q 'records file and journal disagree for \[1000000, 2000000)' r3c_check.txt \
        && grep -q 'rcs journal' r3c_check.txt && [ -n "$rn_clean" ] && [ "$rn_clean" = "$rn_c" ] && ! grep -q '^NEAR p=1006003 ' r3c.records; then
        msg="$msg c) recdrop: exit 0, the checker FAILS: records file and journal disagree for [1000000, 2000000) ($(grep -o 'rn journal [0-9]* file [0-9]*' r3c_check.txt | head -1), rcs too), journal counts = the clean run's;"
    else msg="$msg c) recdrop NOT caught (exit $rc);"; ok=0; fi
    # d) one record of the clean file edited (v + 1) in a copy: the record fails its definition
    local n
    n=$(grep -n -m1 ' row=W6 L=1000 v=' r3_clean.records | cut -d: -f1)
    python3 "$S/edit_copy.py" record r3_clean.records r3d.records --line "$n" --v-plus 1 > r3d_edit.txt 2>&1
    python3 "$S/check_journal.py" --journal r3_clean.journal --hits r3_clean.hits --records r3d.records --lo 1e6 --hi 2e6 \
        > r3d_check.txt 2>&1
    if passed r3d_edit.txt && ! passed r3d_check.txt && grep -q 'record fails the definition (1 records)' r3d_check.txt; then
        msg="$msg d) edited record (line $n, v + 1): the checker FAILS, record fails the definition;"
    else msg="$msg d) edited record NOT caught;"; ok=0; fi
    # e) the checksum of the clean journal edited (rcs + 1) in a copy: records file and journal disagree (rcs)
    python3 "$S/edit_copy.py" journal r3_clean.journal r3e.journal --key rcs --plus 1 > r3e_edit.txt 2>&1
    python3 "$S/check_journal.py" --journal r3e.journal --hits r3_clean.hits --records r3_clean.records --lo 1e6 --hi 2e6 \
        > r3e_check.txt 2>&1
    if passed r3e_edit.txt && ! passed r3e_check.txt && grep -q 'records file and journal disagree for \[1000000, 2000000): rcs journal' r3e_check.txt; then
        msg="$msg e) edited rcs: the checker FAILS, records file and journal disagree (rcs only);"
    else msg="$msg e) edited rcs NOT caught;"; ok=0; fi
    # f) fault lines: refused by the checker without --accept-fault-lines, and a resume shows their interval as todo
    python3 "$S/check_journal.py" --journal r3b.journal --hits r3b.hits --records r3b.records --lo 1e6 --hi 2e6 \
        > r3f_check.txt 2>&1
    cp r3b.journal r3f.journal
    "$EMU" search --rows all --lo 1e6 --hi 2e6 --interval 1e6 --journal r3f.journal --hits r3f.hits --plan-only > r3f_plan.log 2>&1
    if ! passed r3f_check.txt && grep -q 'malformed line 1: status done, fault 1' r3f_check.txt && grep -q 'todo=1,' r3f_plan.log; then
        msg="$msg f) fault lines refused by the checker (fault 1), resume plans the interval (todo=1)"
    else msg="$msg f) fault lines NOT refused"; ok=0; fi
    if [ $ok = 1 ]; then verdict R3 PASS "$msg"; else verdict R3 FAIL "$msg"; fi
}

# R5: the family part with rows off and rows on is byte-identical to the frozen build (wall_s, t_start, t_end, run,
# build masked, rows keys removed for the rows-on run), hits files too (run, build, t masked).
gate_R5() {
    check_disk
    local ok=1 msg="" R a b w r1 r2 r3 cmpok
    for R in "0 100000000 10000000" "99999900000000 100000000000000 10000000" \
             "1152921504605846976 1152921504606846976 1000000"; do
        set -- $R
        a=$1; b=$2; w=$3
        check_disk
        "$FRZ" search --threads "$TH" --progress-s 60 --lo $a --hi $b --interval $w --journal r5_frz_$a.journal \
            --hits r5_frz_$a.hits > r5_frz_$a.log 2>&1
        r1=$?
        emu_search --lo $a --hi $b --interval $w --journal r5_off_$a.journal --hits r5_off_$a.hits > r5_off_$a.log 2>&1
        r2=$?
        emu_search --rows all --lo $a --hi $b --interval $w --journal r5_on_$a.journal --hits r5_on_$a.hits \
            --records r5_on_$a.records > r5_on_$a.log 2>&1
        r3=$?
        python3 "$S/compare_family_lines.py" r5_frz_$a.journal r5_off_$a.journal > r5_cmp_off_$a.txt 2>&1
        python3 "$S/compare_family_lines.py" r5_frz_$a.journal r5_on_$a.journal --strip-rows > r5_cmp_on_$a.txt 2>&1
        python3 "$S/compare_family_lines.py" --hits r5_frz_$a.hits r5_off_$a.hits > r5_cmph_off_$a.txt 2>&1
        python3 "$S/compare_family_lines.py" --hits r5_frz_$a.hits r5_on_$a.hits > r5_cmph_on_$a.txt 2>&1
        python3 "$S/compare_records.py" r5_on_$a.records --journal r5_on_$a.journal > r5_recj_$a.txt 2>&1
        cmpok=1
        for f in r5_cmp_off_$a.txt r5_cmp_on_$a.txt r5_cmph_off_$a.txt r5_cmph_on_$a.txt; do passed $f || cmpok=0; done
        local nlines nrec
        nlines=$(grep -c . r5_frz_$a.journal)
        nrec=$(grep -o 'rows all ([^)]*): [0-9]* records' r5_on_$a.log | grep -o '[0-9]* records')
        if [ $r1 = 0 ] && [ $r2 = 0 ] && [ $r3 = 0 ] && [ $cmpok = 1 ] && passed r5_recj_$a.txt && ! grep -q '"rows"' r5_off_$a.journal; then
            msg="$msg [$a, $b): $nlines lines frozen = rows off = rows on (rows keys removed), hits identical, $nrec with counts = journal;"
        else msg="$msg [$a, $b): FAILED (exits $r1 $r2 $r3, compares $cmpok, $(result_of r5_recj_$a.txt | cut -c1-60));"; ok=0; fi
    done
    if [ $ok = 1 ]; then verdict R5 PASS "$msg"; else verdict R5 FAIL "$msg"; fi
}

# P3S: a smoke of the P3 integration (not a plan gate, it overlaps parts of R7 and R9).
gate_P3S() {
    check_disk
    local ok=1 msg="" nsame=0 ndiff=0 sb spec bs py pr cc cr rc
    # (1) the two spec parsers (rows_spec.py and the rowspec mode): same output and exit code, error texts equal
    for sb in all:2357 W:2357 b2:2357 b23:2357 all,-T:2357 W,-W4,-W8:2357 W2,R3/2,T8,P10:2357 -T:2357 W3:2 b35:2357 \
              W:7 all:2 Q7:2357 P:2357 all,-S3-2-1:2357 R:2 W,,R:2357 R5/4:23 R7/6:2 b2357:2357 all,-b2:2357 T:2357 \
              S:2357 R:2357 off:2357 W2,-W2:2357 all,-all,W5:2357 b57:57 b57:5 T100,R4375/4374:2357 W,:2357 -:2357 \
              all,-W3:35 W1000,W1000:2 R4375/4374:357 S5-3-2:235 P10:2357; do
        spec=${sb%:*}; bs=${sb##*:}
        py=$(python3 "$S/rows_spec.py" "$spec" --bases "$bs" 2>&1); pr=$?
        cc=$("$EMU" rowspec --rows "$spec" --bases "$bs" 2>&1); cr=$?
        if [ "${py#rows_spec: }" = "${cc#fqgpu: }" ] && [ $pr = $cr ]; then nsame=$((nsame + 1))
        else ndiff=$((ndiff + 1)); echo "rowspec DIFF --rows $spec --bases $bs: python [$pr] $py | C++ [$cr] $cc" >> p3s_rowspec.txt; fi
    done
    if [ $ndiff = 0 ]; then msg="rowspec = rows_spec.py on $nsame specs;"; else msg="rowspec DIFFERS on $ndiff of $((nsame + ndiff)) specs;"; ok=0; fi
    # (2) refusals, exit 2 before any file is written
    local nref=0 bad=""
    ref() {   # expected message part, then the arguments
        local want=$1; shift
        "$EMU" "$@" > p3s_ref.out 2>&1 < /dev/null
        local r=$?
        if [ $r = 2 ] && grep -qF -- "$want" p3s_ref.out; then nref=$((nref + 1)); else bad="$bad [$* -> $r]"; fi
    }
    local J="--lo 1e6 --hi 2e6 --interval 1e6 --journal p3s_never.journal --hits p3s_never.hits --plan-only"
    ref "search mode only" residues --lo 11 --hi 100 --rows all
    ref "search mode only" list --rows W
    ref "W3 needs base 3, which --bases 2 turns off" search $J --rows W3 --bases 2
    ref "starts with a removal" search $J --rows -T
    ref "unknown row atom Q7" search $J --rows Q7
    ref "is not in the selection" search $J --rows T6 --fault-kind rowval --fault-row W2 --fault-p 1006003
    ref "need --rows SPEC" search $J --records p3s_never.records
    ref "needs --rows-filter 1 or 2" search $J --rows all --rows-filter 0 --fault-kind rowmargin --fault-row T96
    ref "outside the selection, T6 is selected" search $J --rows all --fault-kind selleak --fault-row T6 --fault-p 1006003
    ref "--rows-filter must be 0, 1 or 2" search $J --rows all --rows-filter 3
    ref "unknown --fault-row W11" search $J --rows all --fault-kind rowmiss --fault-row W11 --fault-p 1006003
    ref "needs --fault-p" search $J --rows all --fault-kind rowval --fault-row W2
    if [ -z "$bad" ] && [ ! -e p3s_never.journal ] && [ ! -e p3s_never.records ]; then msg="$msg $nref refusals exit 2 with their message, nothing written;"
    else msg="$msg refusals FAILED:$bad;"; ok=0; fi
    # (3) the selection guard (selleak, R9 b1 and b2 of the plan): exit 5, no journal line
    emu_search --bases 2 --rows all --fault-kind selleak --fault-row T6 --fault-p 1006003 --lo 1e6 --hi 2e6 --interval 1e6 \
        --journal p3s_b1.journal --hits p3s_b1.hits --records p3s_b1.records > p3s_b1.log 2>&1
    rc=$?
    local rc2
    emu_search --rows W --fault-kind selleak --fault-row T8 --fault-p 1006003 --lo 1e6 --hi 2e6 --interval 1e6 \
        --journal p3s_b2.journal --hits p3s_b2.hits --records p3s_b2.records > p3s_b2.log 2>&1
    rc2=$?
    if [ $rc = 5 ] && grep -q 'record of entry T6 at p=1006003 outside the selection' p3s_b1.log && [ ! -s p3s_b1.journal ] \
        && [ $rc2 = 5 ] && grep -q 'record of entry T8 at p=1006003 outside the selection' p3s_b2.log && [ ! -s p3s_b2.journal ] \
        && [ ! -s p3s_b1.records ] && [ ! -s p3s_b2.records ]; then
        msg="$msg selleak T6 (unsupported) and T8 (deselected): exit 5, nothing journaled;"
    else msg="$msg selection guard FAILED (exits $rc $rc2);"; ok=0; fi
    # (4) the residue guard: the E6(a) bit flip of r_3 at 1000003 with rows on
    emu_search --rows T --fault-kind residue --fault-p 1000003 --fault-base 3 --lo 1e6 --hi 2e6 --interval 1e6 \
        --journal p3s_rg.journal --hits p3s_rg.hits --records p3s_rg.records > p3s_rg.log 2>&1
    rc=$?
    if [ $rc = 5 ] && grep -q '^STOP residue guard: 1 prime(s) in \[1000000, 2000000) gave t_b >= p (first p=1000003)' p3s_rg.log \
        && grep -q '"rbad":1,' p3s_rg.journal && grep -q '"status":"mismatch"' p3s_rg.journal; then
        msg="$msg residue guard: exit 5, rbad 1 (first p=1000003), status mismatch;"
    else msg="$msg residue guard FAILED (exit $rc);"; ok=0; fi
    # (5) runs for the resume rule: rows W, bases 2 rows all (and r3_clean.journal of gate R3, rows all, made here if absent)
    if [ ! -s r3_clean.journal ]; then
        emu_search --rows all --lo 1e6 --hi 2e6 --interval 1e6 --journal r3_clean.journal --hits r3_clean.hits \
            --records r3_clean.records > r3_clean.log 2>&1
    fi
    emu_search --rows W --lo 1e6 --hi 2e6 --interval 1e6 --journal p3s_w.journal --hits p3s_w.hits --records p3s_w.records > p3s_w.log 2>&1
    emu_search --bases 2 --rows all --lo 1e6 --hi 2e6 --interval 1e6 --journal p3s_bb2.journal --hits p3s_bb2.hits \
        --records p3s_bb2.records > p3s_bb2.log 2>&1
    local nres=0 rbadr=""
    plan() {   # expected todo count, journal, then options
        local want=$1 jr=$2; shift 2
        "$EMU" search --lo 1e6 --hi 2e6 --interval 1e6 --journal "$jr" --hits p3s_never.hits --plan-only "$@" > p3s_plan.out 2>&1
        if grep -q "todo=$want," p3s_plan.out; then nres=$((nres + 1)); else rbadr="$rbadr [$jr $* want todo=$want: $(grep -o 'todo=[0-9]*' p3s_plan.out)]"; fi
    }
    plan 0 r3_clean.journal --rows W
    plan 0 r3_clean.journal --rows b2
    plan 0 r3_clean.journal
    plan 0 r3_clean.journal --rows all
    plan 1 p3s_w.journal --rows all
    plan 0 p3s_w.journal --rows W2,W1000
    plan 1 p3s_w.journal --rows W,T2
    plan 1 p3s_bb2.journal --bases 2357 --rows all
    plan 0 p3s_bb2.journal --bases 2 --rows b2
    plan 1 p3s_bb2.journal --bases 2357
    plan 1 p3s_rg.journal --rows T
    if [ -s r3a.journal ]; then plan 1 r3a.journal --rows all; fi
    if [ -z "$rbadr" ]; then msg="$msg resume rule: $nres plan-only cases as expected (superset, bases, mismatch and rbad lines refused);"
    else msg="$msg resume rule FAILED:$rbadr;"; ok=0; fi
    # (6) the partial-overlap guard (plan-only and a real run), exit 2, nothing written
    "$EMU" search --rows all --lo 1e6 --hi 3e6 --interval 2e6 --journal r3_clean.journal --hits p3s_never.hits --plan-only > p3s_ov1.out 2>&1
    rc=$?
    cp r3_clean.journal p3s_ov.journal
    "$EMU" search --rows all --lo 1e6 --hi 3e6 --interval 2e6 --journal p3s_ov.journal --hits p3s_ov.hits --records p3s_ov.records > p3s_ov2.out 2>&1
    rc2=$?
    if [ $rc = 2 ] && [ $rc2 = 2 ] && grep -q 'would partially overlap journal line \[1000000, 2000000)' p3s_ov1.out \
        && grep -q 'would partially overlap journal line \[1000000, 2000000)' p3s_ov2.out && cmp -s r3_clean.journal p3s_ov.journal \
        && [ ! -e p3s_ov.records ]; then msg="$msg overlap guard: exit 2 in plan-only and in a run, nothing written;"
    else msg="$msg overlap guard FAILED (exits $rc $rc2);"; ok=0; fi
    # (7) a torn records file: newline + REPAIR_TORN_LINE marker, the file still reads, counts = journal
    printf 'NEAR p=1' > p3s_torn.records
    emu_search --rows W2 --lo 1000000 --hi 1100000 --interval 100000 --journal p3s_torn.journal --hits p3s_torn.hits \
        --records p3s_torn.records > p3s_torn.log 2>&1
    rc=$?
    python3 "$S/compare_records.py" p3s_torn.records --journal p3s_torn.journal > p3s_torn_cmp.txt 2>&1
    if [ $rc = 0 ] && grep -q '^REPAIR the records file' p3s_torn.log && grep -q '^REPAIR_TORN_LINE run=' p3s_torn.records \
        && passed p3s_torn_cmp.txt; then msg="$msg torn records file repaired and readable;"
    else msg="$msg torn records file FAILED (exit $rc);"; ok=0; fi
    # (8) the output does not depend on --rows-host-threads (records file, run= masked, same order)
    emu_search --rows all --rows-host-threads 1 --lo 1e6 --hi 2e6 --interval 1e6 --journal p3s_h1.journal --hits p3s_h1.hits \
        --records p3s_h1.records > p3s_h1.log 2>&1
    python3 "$S/compare_family_lines.py" --hits r3_clean.records p3s_h1.records > p3s_h1_cmp.txt 2>&1
    if passed p3s_h1_cmp.txt; then msg="$msg host threads 1 vs 4: records files identical;"
    else msg="$msg host threads FAILED;"; ok=0; fi
    # (9) filter modes 0, 1, 2 above 2^32 (a short R7): identical record sets, rxp = primes in modes 0 and 2
    local F
    for F in 0 1 2; do
        emu_search --rows all --rows-filter $F --lo 4294967296 --hi 4344967296 --interval 50000000 --journal p3s_f$F.journal \
            --hits p3s_f$F.hits --records p3s_f$F.records > p3s_f$F.log 2>&1
    done
    python3 "$S/compare_records.py" p3s_f0.records p3s_f1.records p3s_f2.records > p3s_f_cmp.txt 2>&1
    python3 "$S/compare_records.py" p3s_f1.records --journal p3s_f1.journal > p3s_f1_j.txt 2>&1
    local pr0 x0 x1 x2
    pr0=$(grep -o '"primes":[0-9]*' p3s_f0.journal | cut -d: -f2)
    x0=$(grep -o '"rxp":[0-9]*' p3s_f0.journal | cut -d: -f2)
    x1=$(grep -o '"rxp":[0-9]*' p3s_f1.journal | cut -d: -f2)
    x2=$(grep -o '"rxp":[0-9]*' p3s_f2.journal | cut -d: -f2)
    if passed p3s_f_cmp.txt && passed p3s_f1_j.txt && [ -n "$x0" ] && [ "$x0" = "$pr0" ] && [ "$x2" = "$pr0" ] && [ "$x1" -lt "$x0" ]; then
        msg="$msg filter modes 0/1/2 on [2^32, 2^32 + 5*10^7): $(result_of p3s_f_cmp.txt | grep -o 'first: [0-9]* records[^.]*'), rxp $x0 / $x1 / $x2 of $pr0 primes"
    else msg="$msg filter modes FAILED (rxp $x0 $x1 $x2 of $pr0)"; ok=0; fi
    if [ $ok = 1 ]; then verdict P3S PASS "$msg"; else verdict P3S FAIL "$msg"; fi
}

# R2: the known exact values above 10^6 (scripts/rows_known_terms.txt, 23 primes) re-found: for each prime p one
# interval [p - 500000, p + 500000) with --rows all, every listed (label, v) an exact record at p, the checker
# (records by the definition, --rows-require all, the recomputation of the line with its rows) passes.
gate_R2() {
    check_disk
    local ok=1 msg="" np=0 nt=0 p lo hi lab v rc bad=""
    for p in $(grep -v '^#' "$S/rows_known_terms.txt" | cut -d' ' -f2 | sort -n -u); do
        check_disk
        lo=$((p - 500000)); hi=$((p + 500000))
        emu_search --rows all --lo $lo --hi $hi --interval 1000000 --journal r2_$p.journal --hits r2_$p.hits \
            --records r2_$p.records > r2_$p.log 2>&1
        rc=$?
        python3 "$S/check_journal.py" --journal r2_$p.journal --hits r2_$p.hits --records r2_$p.records \
            --rows-require all --lo $lo --hi $hi --recompute $lo --jobs "$TH" > r2_${p}_check.txt 2>&1
        local pok=1
        [ $rc = 0 ] && passed r2_${p}_check.txt && grep -q "IDENTICAL to the line's records" r2_${p}_check.txt || pok=0
        while read -r lab pp v rest; do
            [ "$pp" = "$p" ] || continue
            nt=$((nt + 1))
            grep -q "^NEAR p=$p row=$lab L=[0-9]* v=$v exact=1 run=" r2_$p.records || { pok=0; bad="$bad $lab@$p"; }
        done < <(grep -v '^#' "$S/rows_known_terms.txt")
        np=$((np + 1))
        [ $pok = 1 ] || { ok=0; bad="$bad [$p: exit $rc, $(result_of r2_${p}_check.txt | cut -c1-80)]"; }
    done
    msg="$np primes, $nt (row, p, v) terms of rows_known_terms.txt found as exact records, every line checked (records by the definition, rows recomputed)"
    if [ $ok = 1 ] && [ $np = 23 ]; then verdict R2 PASS "$msg"; else verdict R2 FAIL "$msg; FAILED:$bad"; fi
}

# R4: the frozen gates E1..E8 with rows off (8 PASS) and E2 E3 E4 E6 E7 E8 with FQ_ROWS=all (6 PASS), each set in its
# own subfolder of the gate folder (r4_off/, r4_on/). FQ_R4_OFF / FQ_R4_ON choose the E gates run now (default all of
# them, "-" runs none), so that a round can be split into runs of under 30 minutes; the verdict reads the last
# verdict of every E gate in both subfolders.
gate_R4() {
    check_disk
    local off=${FQ_R4_OFF:-E1 E2 E3 E4 E5 E6 E7 E8} on=${FQ_R4_ON:-E2 E3 E4 E6 E7 E8}
    if [ "$off" != "-" ]; then
        FQ_OUT_DIR=$OUT/r4_off FQ_ROWS= bash "$S/gates_emu.sh" $off > r4_off_$(date -u +%H%M%S).log 2>&1
    fi
    if [ "$on" != "-" ]; then
        FQ_OUT_DIR=$OUT/r4_on FQ_ROWS=all bash "$S/gates_emu.sh" $on > r4_on_$(date -u +%H%M%S).log 2>&1
    fi
    cd "$OUT"
    local ok=1 msg="" g v
    for g in E1 E2 E3 E4 E5 E6 E7 E8; do
        v=$(grep "^VERDICT $g: " r4_off/verdicts.txt 2>/dev/null | tail -1 | cut -d' ' -f3)
        msg="$msg off $g ${v:-missing};"
        [ "$v" = PASS ] || ok=0
    done
    for g in E2 E3 E4 E6 E7 E8; do
        v=$(grep "^VERDICT $g: " r4_on/verdicts.txt 2>/dev/null | tail -1 | cut -d' ' -f3)
        msg="$msg rows all $g ${v:-missing};"
        [ "$v" = PASS ] || ok=0
    done
    msg="$msg verdict lines in r4_off/verdicts.txt and r4_on/verdicts.txt"
    if [ $ok = 1 ]; then verdict R4 PASS "$msg"
    elif { [ "$off" = "-" ] || [ "$on" = "-" ]; } && ! echo "$msg" | grep -q 'FAIL'; then
        # a split round: one part was skipped on purpose and nothing failed, so no verdict yet (the run of the other
        # part writes it)
        echo "R4 part done, no verdict yet (the other part is still to run):$msg"
    else verdict R4 FAIL "$msg"; fi
}

# R6: record counts on [10^9, 10^10) against the heuristic (2L + 1)(ln ln 10^10 - ln ln 10^9) per entry, |z| < 5 for
# every entry, and the checker on the run (about 25 minutes on 4 threads). FQ_R6_PART_HI=X runs only the search on
# [10^9, X) (X a multiple of 10^9) and writes no verdict: a later R6 resumes the same journal from X, so a loaded
# machine can split the gate into runs of under 30 minutes (the resume with rows on is exercised on the way).
gate_R6() {
    check_disk
    if [ -n "${FQ_R6_PART_HI:-}" ]; then
        emu_search --rows all --lo 1e9 --hi "$FQ_R6_PART_HI" --interval 1e9 --journal r6.journal --hits r6.hits \
            --records r6.records > r6_part.log 2>&1
        echo "R6 part [1e9, $FQ_R6_PART_HI) done (exit $?), no verdict yet: $(grep '^RESULT' r6_part.log | cut -c1-200)"
        return
    fi
    emu_search --rows all --lo 1e9 --hi 1e10 --interval 1e9 --journal r6.journal --hits r6.hits --records r6.records \
        > r6.log 2>&1
    local rc=$?
    python3 "$S/check_journal.py" --journal r6.journal --hits r6.hits --records r6.records --rows-require all \
        --lo 1e9 --hi 1e10 --jobs "$TH" > r6_check.txt 2>&1
    python3 "$S/rows_heuristic.py" --records r6.records --lo 1e9 --hi 1e10 > r6_heuristic.txt 2>&1
    local msg="search exit $rc; checker: $(result_of r6_check.txt | cut -c1-200); heuristic: $(result_of r6_heuristic.txt | cut -c1-330)"
    if [ $rc = 0 ] && passed r6_check.txt && passed r6_heuristic.txt; then verdict R6 PASS "$msg"; else verdict R6 FAIL "$msg"; fi
}

# R7: filter soundness above 2^32. Filter modes 0, 1, 2 on [2^32, 2^32 + 10^9) give the same (p, row, v) set, the
# checker passes on mode 1 (records by the definition, the first line recomputed with its rows), rxp per mode
# (erratum B3-2): modes 0 and 2 take the exact path at every prime (rxp = primes), mode 1 at most twice the predicted
# (8.1e-5 per prime for the class filter, plus the primes with a record) and at least the primes with a record. Red
# arm: the T96 class margin 0 (--fault-kind rowmargin) in modes 1 and 2 must miss at least 10 records of the clean set,
# all of them T records, add none. Then the three modes on [2^60 - 10^7, 2^60), with --recompute-mr on one line.
sum_key() {   # sum of the integer key $1 over the lines of the journal $2
    local s=0 x
    for x in $(grep -o "\"$1\":[0-9]*" "$2" | cut -d: -f2); do s=$((s + x)); done
    echo $s
}
gate_R7() {
    check_disk
    local ok=1 msg="" F A=4294967296 B=5294967296
    for F in 0 1 2; do
        emu_search --rows all --rows-filter $F --lo $A --hi $B --interval 100000000 --journal r7_f$F.journal \
            --hits r7_f$F.hits --records r7_f$F.records > r7_f$F.log 2>&1 || ok=0
    done
    python3 "$S/compare_records.py" r7_f0.records r7_f1.records r7_f2.records > r7_compare.txt 2>&1
    python3 "$S/check_journal.py" --journal r7_f1.journal --hits r7_f1.hits --records r7_f1.records --rows-require all \
        --lo $A --hi $B --recompute $A --jobs "$TH" > r7_check.txt 2>&1
    passed r7_compare.txt && passed r7_check.txt || ok=0
    local primes x0 x1 x2 nrecp bound
    primes=$(sum_key primes r7_f1.journal)
    x0=$(sum_key rxp r7_f0.journal); x1=$(sum_key rxp r7_f1.journal); x2=$(sum_key rxp r7_f2.journal)
    nrecp=$(grep -o '^NEAR p=[0-9]*' r7_f1.records | sort -u | wc -l)
    bound=$(( (162 * primes) / 1000000 + 2 * nrecp ))
    local rxok=1
    [ "$x0" = "$primes" ] && [ "$x2" = "$primes" ] && [ "$x1" -le "$bound" ] && [ "$x1" -ge "$nrecp" ] || rxok=0
    [ $rxok = 1 ] || ok=0
    msg="modes 0/1/2: $(result_of r7_compare.txt | grep -o 'first: .*'), checker: $(result_of r7_check.txt | cut -c1-120); rxp $x0 / $x1 / $x2 of $primes primes ($nrecp primes with a record, mode 1 bound 2 * (8.1e-5 primes + those) = $bound): $([ $rxok = 1 ] && echo ok || echo FAILED)"
    for F in 1 2; do
        emu_search --rows all --rows-filter $F --fault-kind rowmargin --fault-row T96 --lo $A --hi $B --interval 100000000 \
            --journal r7_red$F.journal --hits r7_red$F.hits --records r7_red$F.records > r7_red$F.log 2>&1
    done
    python3 "$S/compare_records.py" --expect-missing r7_f0.records r7_red1.records r7_red2.records > r7_red_compare.txt 2>&1
    if passed r7_red_compare.txt; then
        msg="$msg; red arm (T96 class margin 0): modes 1 and 2 $(grep -o 'misses [0-9]* of the [0-9]* records' r7_red_compare.txt | tr '\n' ' ' | sed 's/ $//'), all T, none added: FIRES"
    else msg="$msg; red arm NOT as expected: $(grep '^expect-missing' r7_red_compare.txt | cut -c1-200 | tr '\n' ' ')"; ok=0; fi
    local TA=1152921504596846976 TB=1152921504606846976
    for F in 0 1 2; do
        emu_search --rows all --rows-filter $F --lo $TA --hi $TB --interval 1000000 --journal r7_top_f$F.journal \
            --hits r7_top_f$F.hits --records r7_top_f$F.records > r7_top_f$F.log 2>&1 || ok=0
    done
    python3 "$S/compare_records.py" r7_top_f0.records r7_top_f1.records r7_top_f2.records > r7_top_compare.txt 2>&1
    python3 "$S/check_journal.py" --journal r7_top_f1.journal --hits r7_top_f1.hits --records r7_top_f1.records \
        --rows-require all --lo $TA --hi $TB --recompute-mr $TA --jobs "$TH" > r7_top_check.txt 2>&1
    if passed r7_top_compare.txt && passed r7_top_check.txt && grep -q "IDENTICAL to the line's records" r7_top_check.txt; then
        msg="$msg; [2^60 - 10^7, 2^60): modes 0/1/2 $(result_of r7_top_compare.txt | grep -o 'first: [0-9]* records'), identical, checker PASS with one line recomputed by Miller-Rabin (rows too)"
    else msg="$msg; [2^60 - 10^7, 2^60) FAILED"; ok=0; fi
    if [ $ok = 1 ]; then verdict R7 PASS "$msg"; else verdict R7 FAIL "$msg"; fi
}

# R9: the selection (R-CONF). Ranges A = [10^6, 2 * 10^6) (interval 10^6) and B = [2^32, 2^32 + 2 * 10^8) (interval
# 10^8), eight runs each (table of PLAN_ROWS_V2 8 R9): (i) the two parsers agree with each other and with the journal,
# (ii) every run's records = run 1's restricted to its rsel, (iii) the checker passes with the run's --rows-require,
# (iv) the plan-only resume cases; red arms a, b1, b2, c, c', d, e, f, each failing for its stated reason.
R9_OPTS=("" "--rows all" "--rows W" "--rows W2,R3/2,T8,P10" "--rows all,-T" "--bases 2 --rows all" "--bases 35 --rows all"
         "--bases 7 --rows W" "--rows b2")
R9_REQ=("" "all" "W" "W2,R3/2,T8,P10" "all,-T" "b2" "b35" "W7,W49,W343" "b2")
gate_R9() {
    check_disk
    local ok=1 msg="" R n lo hi iv o spec bs py cc jr js ndiff=0 nrest=0 nchk=0 bad=""
    for R in A B; do
        if [ $R = A ]; then lo=1000000; hi=2000000; iv=1000000; else lo=4294967296; hi=4494967296; iv=100000000; fi
        for n in 1 2 3 4 5 6 7 8; do
            check_disk
            o=${R9_OPTS[$n]}
            emu_search $o --lo $lo --hi $hi --interval $iv --journal r9_${n}_$R.journal --hits r9_${n}_$R.hits \
                --records r9_${n}_$R.records > r9_${n}_$R.log 2>&1 || { ok=0; bad="$bad run$n$R-exit"; }
            # (i) the two parsers and the journal
            spec=$(echo "$o" | grep -o -- '--rows [^ ]*' | cut -d' ' -f2)
            bs=$(echo "$o" | grep -o -- '--bases [^ ]*' | cut -d' ' -f2); bs=${bs:-2357}
            py=$(python3 "$S/rows_spec.py" "$spec" --bases "$bs" 2>&1)
            cc=$("$EMU" rowspec --rows "$spec" --bases "$bs" 2>&1)
            jr=$(grep -o '"rreq":"[0-9a-f]*"' r9_${n}_$R.journal | sort -u | cut -d'"' -f4)
            js=$(grep -o '"rsel":"[0-9a-f]*"' r9_${n}_$R.journal | sort -u | cut -d'"' -f4)
            if [ "$py" = "$cc" ] && echo "$py" | grep -q "^rreq=$jr rsel=$js "; then :; else ndiff=$((ndiff + 1)); bad="$bad parsers$n$R"; fi
            # (ii) run n's records = run 1's restricted to run n's selection
            python3 "$S/compare_records.py" --restrict r9_${n}_$R.journal r9_1_$R.records r9_${n}_$R.records \
                > r9_${n}_${R}_restrict.txt 2>&1
            if passed r9_${n}_${R}_restrict.txt; then nrest=$((nrest + 1)); else bad="$bad restrict$n$R"; fi
            # (iii) the checker with the run's --rows-require
            python3 "$S/check_journal.py" --journal r9_${n}_$R.journal --hits r9_${n}_$R.hits --records r9_${n}_$R.records \
                --rows-require "${R9_REQ[$n]}" --lo $lo --hi $hi --jobs "$TH" > r9_${n}_${R}_check.txt 2>&1
            if passed r9_${n}_${R}_check.txt; then nchk=$((nchk + 1)); else bad="$bad check$n$R"; fi
        done
    done
    [ $ndiff = 0 ] && [ $nrest = 16 ] && [ $nchk = 16 ] || ok=0
    msg="16 runs: (i) rows_spec.py = rowspec = journal on $((16 - ndiff)) of 16, (ii) records = run 1's restricted on $nrest of 16 ($(result_of r9_2_A_restrict.txt | grep -o 'first: [0-9]* records') for W on A), (iii) checker PASS on $nchk of 16;"
    # (iv) plan-only resume on copies of range A journals
    local nres=0 rb=""
    plan9() {   # expected todo, journal to copy, options
        local want=$1 src=$2; shift 2
        cp "$src" r9_plan_copy.journal
        "$EMU" search --lo 1e6 --hi 2e6 --interval 1e6 --journal r9_plan_copy.journal --hits r9_plan_never.hits --plan-only "$@" > r9_plan.out 2>&1
        if grep -q "todo=$want," r9_plan.out; then nres=$((nres + 1)); else rb="$rb [$src $* want todo=$want: $(grep -o 'todo=[0-9]*' r9_plan.out)]"; fi
    }
    plan9 0 r9_1_A.journal --rows W
    plan9 0 r9_1_A.journal --rows b2
    plan9 0 r9_1_A.journal
    plan9 1 r9_2_A.journal --rows all
    plan9 1 r9_5_A.journal --bases 2357 --rows all
    if [ -z "$rb" ]; then msg="$msg (iv) plan-only resume: 5 of 5 as expected;"; else msg="$msg (iv) resume FAILED:$rb;"; ok=0; fi
    # red arm (a): usage errors, exit 2
    local na=0 ra=""
    ref9() {
        local want=$1; shift
        "$EMU" search --lo 1e6 --hi 2e6 --interval 1e6 --journal r9_never.journal --hits r9_never.hits "$@" > r9_ref.out 2>&1 < /dev/null
        local r=$?
        if [ $r = 2 ] && grep -qF -- "$want" r9_ref.out; then na=$((na + 1)); else ra="$ra [$* -> $r]"; fi
    }
    ref9 "W3 needs base 3" --rows W3 --bases 2
    ref9 "starts with a removal" --rows -T
    ref9 "unknown row atom Q7" --rows Q7
    ref9 "is not in the selection" --rows T6 --fault-kind rowval --fault-row W2 --fault-p 1006003
    if [ -z "$ra" ] && [ ! -e r9_never.journal ]; then msg="$msg a) 4 usage errors exit 2, nothing written;"; else msg="$msg a) FAILED:$ra;"; ok=0; fi
    # red arms (b1), (b2): the selection guard
    emu_search --bases 2 --rows all --fault-kind selleak --fault-row T6 --fault-p 1006003 --lo 1e6 --hi 2e6 --interval 1e6 \
        --journal r9_b1.journal --hits r9_b1.hits --records r9_b1.records > r9_b1.log 2>&1
    local rc1=$?
    emu_search --rows W --fault-kind selleak --fault-row T8 --fault-p 1006003 --lo 1e6 --hi 2e6 --interval 1e6 \
        --journal r9_b2.journal --hits r9_b2.hits --records r9_b2.records > r9_b2.log 2>&1
    local rc2=$?
    if [ $rc1 = 5 ] && grep -q 'record of entry T6 at p=1006003 outside the selection' r9_b1.log && [ ! -s r9_b1.journal ] \
        && [ $rc2 = 5 ] && grep -q 'record of entry T8 at p=1006003 outside the selection' r9_b2.log && [ ! -s r9_b2.journal ]; then
        msg="$msg b1, b2) selleak T6 (unsupported) and T8 (deselected): exit 5, outside the selection, no journal line;"
    else msg="$msg b1/b2 FAILED (exits $rc1 $rc2);"; ok=0; fi
    # red arms (c), (c'): the selection edited in a copy of run 1's range A journal
    python3 "$S/edit_copy.py" journal r9_1_A.journal r9c.journal --clear-sel W3 > r9c_edit.txt 2>&1
    python3 "$S/check_journal.py" --journal r9c.journal --records r9_1_A.records --lo 1e6 --hi 2e6 > r9c_check.txt 2>&1
    python3 "$S/edit_copy.py" journal r9_1_A.journal r9c2.journal --clear-sel-only W3 > r9c2_edit.txt 2>&1
    python3 "$S/check_journal.py" --journal r9c2.journal --records r9_1_A.records --lo 1e6 --hi 2e6 > r9c2_check.txt 2>&1
    if passed r9c_edit.txt && ! passed r9c_check.txt && grep -q 'records file and journal disagree for \[1000000, 2000000)' r9c_check.txt \
        && grep -q '^WARNING orphan records: ' r9c_check.txt && passed r9c2_edit.txt && ! passed r9c2_check.txt \
        && grep -q 'rsel is not rreq AND supported(bases)' r9c2_check.txt; then
        msg="$msg c) W3 cleared in rreq and rsel: disagree for [1000000, 2000000) and $(grep -o 'orphan records: [0-9]*' r9c_check.txt), c') in rsel only: rsel is not rreq AND supported(bases);"
    else msg="$msg c/c' FAILED;"; ok=0; fi
    # red arm (d): run 5 (bases 2) does not cover all entries, it covers b2
    python3 "$S/check_journal.py" --journal r9_5_A.journal --records r9_5_A.records --lo 1e6 --hi 2e6 --rows-require all > r9d_all.txt 2>&1
    python3 "$S/check_journal.py" --journal r9_5_A.journal --records r9_5_A.records --lo 1e6 --hi 2e6 --rows-require b2 > r9d_b2.txt 2>&1
    if ! passed r9d_all.txt && grep -q '202 required row entries incomplete' r9d_all.txt && passed r9d_b2.txt; then
        msg="$msg d) run 5 with --rows-require all FAILS naming 202 incomplete entries, with b2 PASSES;"
    else msg="$msg d) FAILED;"; ok=0; fi
    # red arm (e): the partial-overlap guard
    cp r9_2_A.journal r9e.journal
    "$EMU" search --rows all --lo 1e6 --hi 3e6 --interval 2e6 --journal r9e.journal --hits r9e.hits --plan-only > r9e.out 2>&1
    local rce=$?
    if [ $rce = 2 ] && grep -q 'would partially overlap journal line \[1000000, 2000000)' r9e.out; then
        msg="$msg e) overlap guard: exit 2, would partially overlap journal line [1000000, 2000000);"
    else msg="$msg e) overlap guard FAILED (exit $rce);"; ok=0; fi
    # red arm (f): orphans are warnings: run 2's records with run 1's appended, checked against run 2's journal
    cat r9_2_A.records r9_1_A.records > r9f.records
    python3 "$S/check_journal.py" --journal r9_2_A.journal --hits r9_2_A.hits --records r9f.records --rows-require W \
        --lo 1e6 --hi 2e6 > r9f_check.txt 2>&1
    if passed r9f_check.txt && grep -q '^WARNING orphan records: 7654 ' r9f_check.txt; then
        msg="$msg f) run 2's journal with run 1's records appended: PASS with WARNING orphan records: 7654"
    else msg="$msg f) orphans FAILED ($(grep -o 'orphan records: [0-9]*' r9f_check.txt))"; ok=0; fi
    if [ $ok = 1 ]; then verdict R9 PASS "$msg"; else verdict R9 FAIL "$msg${bad:+; failed:$bad}"; fi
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

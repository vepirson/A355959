# A355959 and other base 2 prime sequences to 10^16 on a GPU

This repository continues [vepirson/A355963](https://github.com/vepirson/A355963) (CPU search, all k = 2..10, to
10^14) and [vepirson/A355964](https://github.com/vepirson/A355964) (GPU search, all k = 2..10, to 10^15) with base 2
only, so k = 2, 4, 8, to 10^16, plus the base-2 records of the Fermat quotient q_p(2).

Primes p with (p+k)^(p-1) == 1 (mod p^2): k = 2 is [A355959](https://oeis.org/A355959), k = 4 has no OEIS entry,
k = 8 is [A355963](https://oeis.org/A355963). Every prime below 10^16 was tested for k = 2, 4, 8.

**No term in [10^15, 10^16) for k = 2, 4 or 8.** Status: the run is complete, it passes the independent checker, and
below 10^15 every line agrees with vepirson/A355964.

Optimizations by Claude Opus 5.5: the Fermat quotient comes for free from 2^p mod p^2, which the search computes
anyway. A 32-bit fixed-point filter, proved never to miss, decides with a few additions whether a row can be small.
In the base-2 mode the sieve limits the rate at the default chunk size, and `--chunk-log2 23` about doubles the rate
near 10^15 and 10^16.

| k | OEIS | terms below 10^16 |
|---|---|---|
| 2 | [A355959](https://oeis.org/A355959) | 5, 45827 |
| 4 | - | 257 |
| 8 | [A355963](https://oeis.org/A355963) | 1531, 7445287, 87082507068751 |

87082507068751 was new in the CPU search to 10^14.

## The sequences k = +-2^m

All primes 11 <= p < 10^16 with (p + k)^(p-1) == 1 (mod p^2), for k = 2, 4, .., 64 and k = -2, -4, .., -64:

| k | OEIS | terms 11 <= p < 10^16 |
|---|---|---|
| 2 | A355959 | 45827 |
| 4 | | 257 |
| 8 | A355963 | 1531, 7445287, 87082507068751 |
| 16 | | 11, 83, 113, 229, 373, 11003 |
| 32 | | 43, 1997, 3405172531 |
| 64 | | 316370802825523, 655170761390287 |
| -2 | | 11 |
| -4 | | 240960090134627 |
| -8 | | 11, 3881, 52747, 127507, 1075777271, 4439960957744789 |
| -16 | | 17 (trivial), 925015841, 20734275269 |
| -32 | | 13, 31 (trivial), 349, 2593, 451040075579 |
| -64 | | none |

"Trivial" marks p + k = 1 or -1, which satisfies the relation for every p. Primes p < 11 are not covered (5 is a
term of k = 2). The only primes 11 <= p < 10^16 with k^(p-1) == 1 (mod p^2) for k = 2, 4, .., 512 are the Wieferich
primes 1093 and 3511.

How the run finds them: write q_p(2) = (2^(p-1) - 1)/p mod p and k^p == k + p t_k (mod p^2). For k > 0 and p not
dividing k, (p + k)^(p-1) == 1 (mod p^2) holds exactly when t_k == 1 (mod p), and (p - k)^(p-1) == 1 (mod p^2)
exactly when t_k == -1 (mod p). For k = 2^j, t_k == k j q_p(2) and q_p(k) == j q_p(2) (mod p). The run computes 15
multiples of q_p(2), the rows W2, W4, .., W512 (the value q_p(k), k = 2^j, j = 1..9) and T2, T4, .., T64 (the value
t_k), and keeps a record (p, row, v) when the residue v of the value of least absolute value has |v| <= 1000 (for
p <= 2001 only v = 0 for W and v = +1 or -1 for T). The table above is the T records at v = +1 and v = -1, and the
Wieferich line is the W records at v = 0. Records per row:

| row | records | exact | | row | records | exact |
|---|---|---|---|---|---|---|
| W2 | 3163 | 2 | | T2 | 3126 | 2 |
| W4 | 3126 | 2 | | T4 | 3203 | 2 |
| W8 | 3174 | 2 | | T8 | 3172 | 9 |
| W16 | 3066 | 2 | | T16 | 3135 | 9 |
| W32 | 3147 | 2 | | T32 | 3261 | 8 |
| W64 | 3227 | 2 | | T64 | 3119 | 2 |
| W128 | 3173 | 2 | | | | |
| W256 | 3203 | 2 | | | | |
| W512 | 3181 | 2 | | | | |

47476 records, 50 exact. T2 = 2 q_p(2) equals W4 and T4 = 8 q_p(2) equals W256 as linear forms, so those rows have the
same records. The script scripts/rows_base2_results.py writes these tables from the records file and re-checks every
term by its definition with exact integer arithmetic.

The program has 217 rows over the bases 2, 3, 5, 7 (DESIGN.md). Only base 2 ran, so only these 15 are complete, and
nothing is claimed for the others.

## Method

For p not dividing k, (p+k)^(p-1) == 1 (mod p^2) is equivalent to k^p == k + p (mod p^2), so k is a hit when
t_k == 1 (mod p), and t_4, t_8 follow from t_2 by t_(kl) == k t_l + l t_k (mod p). The primes are sieved on the GPU,
2^p mod p^2 < 2^120 is computed by Montgomery arithmetic on two 64-bit limbs, and every hit is re-checked on the host
by the definition with exact arithmetic. This is the program of vepirson/A355964 with `--bases 2`. With rows on, the
power kernel is a copy of its kernel followed by the rows block, and the family fields of its journal lines are
byte-identical to those of the unchanged program (checked on the card, below).

The rows: q_p(2) == 2^-1 t_2 (mod p) is computed exactly in 64 bits without a division. For p > 2^32, q_p(2)/p is
taken as a 32-bit fixed-point fraction, and one addition and one compare per row tell whether the row can be within
1000 of 0 (a margin proved in DESIGN.md section 8 makes the filter never miss). If one can, the exact values are
computed. Below 2^32 every prime takes the exact path. A residue guard stops the run if some t_k >= p. Every record
is re-checked on the host by its definition with exact 128-bit arithmetic before it is written to the records file.

## Checks

```
sha256sum -c certificate/SHA256SUMS
python3 scripts/check_journal.py --journal certificate/rows.journal.gz --hits certificate/rows.hits --records certificate/rows.journal.records.gz --ks 2,4,8 --rows-require b2 --lo 0 --hi 1e16
git clone https://github.com/vepirson/A355964 ../A355964
python3 scripts/compare_journals.py certificate/rows.journal.gz ../A355964/certificate/family.journal.gz --merge --subset
python3 scripts/brute_rows.py 1e7 --jobs 4 > brute_rows_1e7.txt
python3 scripts/check_journal.py --journal certificate/rows.journal.gz --hits certificate/rows.hits --records certificate/rows.journal.records.gz --ks 2,4,8 --rows-require b2 --lo 0 --hi 1e16 --brute-rows brute_rows_1e7.txt
python3 scripts/rows_base2_results.py --out /tmp/rb2 && diff results/records_base2.tsv /tmp/rb2/records_base2.tsv && diff results/rows_base2_zeros.tsv /tmp/rb2/rows_base2_zeros.tsv
```

- The checker (plain Python, no code shared with the program) checks that for k = 2, 4, 8 the 10000 lines of 10^12
  tile [0, 10^16), that the prime counts equal pi(10^n) for n = 12..16 (279238341033925 below 10^16), that each of
  the 6 hits is prime and satisfies the definition, that each of the 47476 records satisfies its definition, that
  the records of every line match its counts and checksum, that the hits p >= 11 of k = 2, 4, 8 are the T records at
  v = +1, and that the 15 base-2 rows cover [0, 10^16): PASS on the card (`certificate/check_journal_card.txt`) and
  again on the files here (`certificate/check_journal_local.txt`).
- The 1000 lines below 10^15 equal the 10000 lines of vepirson/A355964 after merging them by ten: prime counts, the
  base-2 checksum and the hits of k = 2, 4, 8 (`certificate/compare_A355964_0_1e15.txt`). The 100 lines below 10^14
  equal the CPU journal of vepirson/A355963 in the same way (`certificate/compare_A355963_0_1e14.txt`).
- The records of the run below 10^7 (22756) are exactly those of a brute force by the definition over every prime
  below 10^7 (`certificate/check_brute_rows_1e7.txt`, the brute-force listing of about 20 MB is not shipped).
- Card gates, on the binary of the run: the family gates with rows off (7) and on (5) and the rows gates (7) PASS,
  among them every record of all 217 rows below 10^7 against the brute force (443593 records), the known terms of
  23 primes re-found, the filter's reciprocal for all 2^31 cases, and positive controls that must fail
  (`certificate/gates_rtx5090_verdicts.txt`).
- On a line of 10^12 at 10^15 the family fields of `--bases 2 --rows all` (the mode of the run) are byte-identical to
  those of the unchanged program of vepirson/A355964 with `--bases 2` (`certificate/ab_rtx5090.txt`), and the kernels
  this build shares with that program compile to identical machine code
  (`certificate/sass_frozen_kernels_rtx5090.txt`).

## Scope

[0, 10^15) rests on two GPU runs of the same family kernels (this one and vepirson/A355964, which also recomputed a
sample above 10^14 on a CPU), and [0, 10^14) also on the independent CPU program of vepirson/A355963. [10^15, 10^16)
rests on this run alone: no line above 10^15 was recomputed, so a missed term or record there rests on the program
being correct. The records below 10^7 equal a brute force by the definition (card gate R1, and the production records
with the checker's `--brute-rows`), above that their completeness rests on the program. Only base 2 ran:
k = 3, 5, 6, 7, 9, 10 are not covered above 10^15 (vepirson/A355964 covers them below 10^15), and the rows of the
bases 3, 5, 7 are not covered at all. A CPU recomputation of a sample of lines above 10^15 has not been done
(`scripts/sample_intervals.py` draws one). The W rows here are a by-product.

## Build and run

Linux or WSL, g++ with C++17, Python 3.8+, CUDA 12.8+ for the RTX 5090 (11.8 is enough for sm_89 and sm_90).

```
git clone https://github.com/vepirson/A355963 ../A355963   # the reference CPU program of the gates
git clone https://github.com/vepirson/A355964 ../A355964   # the unchanged GPU program, the reference of gate R5
bash scripts/build_gpu.sh 120   # bin/fqgpu for sm_120 (89 = RTX 4090, 90 = H100), no -use_fast_math
bash scripts/build_emu.sh       # bin/fqgpu_emu, the same source on the CPU, and the reference programs
bash scripts/gates_rows.sh      # rows gates on the emulator
bin/fqgpu search --lo 0 --hi 1e16 --interval 1e12 --bases 2 --rows all --chunk-log2 23 --progress-s 60 --journal rows.journal --hits rows.hits
```

The run appends one JSON line per interval to the journal (primes counted, the base-2 residue checksum, hits per k,
the row table id, record counts and their checksum), writes the records to `rows.journal.records`, and resumes where
it stopped. `--rows SPEC` selects rows (`all`, `W`, `T`, `b2`, a label such as `W2`), `--bases` turns base chains
off, `--rows off` (the default) is the family program alone. Options, limits (B <= 2^60), the row table, the proofs
of the filter and the selection grammar: [DESIGN.md](DESIGN.md).

## The card and measured times

A rented RTX 5090, CUDA 13.3, the build of `certificate/BUILD.txt`, from 2026-12-13 00:27 to 2026-12-14 05:24 UTC:

| range | primes | time | primes per second |
|---|---|---|---|
| [0, 10^16), k = 2, 4, 8 and the 15 base-2 rows | 279238341033925 | 28.9 h | 2.68 * 10^9 |

70 percent of the time was spent in the power kernel and 26 percent in the sieve
(`certificate/run_rows_0_1e16.log.gz`). On 10^12-wide lines at 10^16 the base-2 mode ran 2.54 * 10^9 primes per
second with `--chunk-log2 23` and 1.18 * 10^9 with the default chunk, and rows on cost at most 0.72 percent of the
rate in the 12 configurations measured (`certificate/rates_rtx5090.txt`, A/B in `certificate/ab_rtx5090.txt`).

Heuristic: about ln(ln y / ln x) terms per k in [x, y), so 0.065 per k in [10^15, 10^16).

## Files

- `src/`: `fqgpu.cu` (host), `kernels.cuh`, `dev_arith.cuh`, `host_slow.hpp`, `emu.hpp` (the family program),
  `kernels_rows.cuh`, `rows_dev.cuh`, `rows_host.hpp`, `rows_test.hpp` (the rows), `rows_table.h` and
  `rows_filter.cuh` (generated by `scripts/gen_rows.py`, with `rows/rows.json`), the exact sources of the run
  (`certificate/SOURCE_SHA256`).
- The reference programs of the gates are not copied here: `scripts/build_emu.sh` builds them from clones of
  vepirson/A355963 and vepirson/A355964 next to this folder (see "Build and run").
- `scripts/`: build, gates, checker, brute forces, journal and record comparisons, the selection parser
  `rows_spec.py`, the known terms `rows_known_terms.txt`, the base-2 result files `rows_base2_results.py`, the sample
  of lines `sample_intervals.py`, `make_sha256sums.sh`.
- `results/`: `terms.tsv`, `summary.json` (written by the checker), `records_base2.tsv`, `rows_base2_zeros.tsv`.
- `certificate/`: journal, records, hits and log of the run, the check and comparison outputs above, the card gates,
  A/B and rate tables, the ptxas report, the build record, `SHA256SUMS`.

Comments in `src/` and `scripts/` cite sections of the development plan PLAN_ROWS_V2, which is not part of this
repository. DESIGN.md sections 7 to 11 hold the same rules.

## License and citation

MIT, see [LICENSE](LICENSE). Cite with [CITATION.cff](CITATION.cff).

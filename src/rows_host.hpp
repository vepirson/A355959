// rows_host.hpp - host side of the rows add-on of fqgpu (PLAN_ROWS_V2 sections 5 and 6, 2026-12-12): the selection
// language R-CONF (5.2, the C++ parser that gate R9 compares with scripts/rows_spec.py through the rowspec mode), the
// 217-bit masks rreq / rsel as 55 hex digits, the re-check of every record by its definition with unsigned __int128
// powers mod p^2 over host threads (5.4 step 3, Q12), the record checksum (5.4 step 4), the records file with its
// torn-line repair and marker (5.4, 6), and the partial-overlap test of the resume rule (5.2).
//
// Re-check forms (S = s mod p, m = p^2), each with p >= 11, |s| <= (p-1)/2, a <= p < b and rule R5f from the table's
// per-entry parameters (p > pfull: |s| <= L, else s in the exact set):
//   W a:        a^(p-1) == 1 + p S (mod m)             R num/den:  num^(p-1) == den^(p-1) (1 + p S) (mod m)
//   T a:        a^p == a + p S (mod m)                  sum rows:   sum_j l_j (j^p - j) == p S (mod m)
// They use slow_powmod / slow_mulmod of the frozen host_slow.hpp (double-and-add, no Montgomery), independent of the
// device chains and of the linear forms.
// Verification discipline: every record is checked by its definition before it is written; the parser is
// independent of rows_spec.py (gate R9 compares the two); exact integer arithmetic only.
#pragma once
#include "rows_dev.cuh"
#include "host_slow.hpp"
#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

// ------------------------------------------------------------------------------------------------ entry sets
static inline bool rows_bit(const u32* w, int e) { return (w[e >> 5] >> (e & 31)) & 1u; }
static inline void rows_set(u32* w, int e) { w[e >> 5] |= 1u << (e & 31); }
static inline void rows_clear_all(u32* w) { for (int i = 0; i < FQ_SELW; ++i) w[i] = 0; }
static inline int rows_count(const u32* w) {
    int n = 0;
    for (int e = 0; e < FQ_NROWS; ++e) n += rows_bit(w, e);
    return n;
}

// 217-bit set as 55 lowercase hex digits, most significant first (bit e = entry e, the top 3 bits 0).
static std::string rows_mask_hex(const u32* w) {
    std::string s;
    for (int i = 54; i >= 0; --i) {
        unsigned nib = 0;
        for (int b = 0; b < 4; ++b) {
            const int e = 4 * i + b;
            if (e < FQ_NROWS && rows_bit(w, e)) nib |= 1u << b;
        }
        s += "0123456789abcdef"[nib];
    }
    return s;
}
// The inverse: exactly 55 lowercase hex digits, no bit at or above FQ_NROWS. False otherwise.
static bool rows_hex_parse(const std::string& s, u32* w) {
    rows_clear_all(w);
    if (s.size() != 55) return false;
    for (int i = 0; i < 55; ++i) {
        const char c = s[54 - i];   // digit i counted from the least significant end
        unsigned nib;
        if (c >= '0' && c <= '9') nib = (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') nib = (unsigned)(c - 'a' + 10);
        else return false;
        for (int b = 0; b < 4; ++b) {
            if (!((nib >> b) & 1u)) continue;
            const int e = 4 * i + b;
            if (e >= FQ_NROWS) return false;
            rows_set(w, e);
        }
    }
    return true;
}

static bool rows_parse_bases(const std::string& s, unsigned& m) {   // non-empty strictly increasing subsequence of 2357
    static const char* full = "2357";
    m = 0;
    size_t pos = 0;
    for (char c : s) {
        const char* f = c ? strchr(full + pos, c) : nullptr;
        if (!f) return false;
        pos = (size_t)(f - full) + 1;
        m |= 1u << (f - full);
    }
    return m != 0;
}
static std::string rows_bases_str(unsigned m) {
    std::string s;
    for (int j = 0; j < 4; ++j) if ((m >> j) & 1) s += std::to_string(FQ_BASES[j]);
    return s;
}

static int rows_label_id(const std::string& lab) {
    for (int e = 0; e < FQ_NROWS; ++e) if (lab == FQ_ROW_LABEL[e]) return e;
    return -1;
}

// ------------------------------------------------------------------------------------------------ R-CONF parser
struct RowSel {
    u32 req[FQ_SELW], sel[FQ_SELW];
    int n_req = 0, n_sel = 0;
    std::vector<int> autod;   // entries in rreq and not in rsel (removed by --bases), ascending
};

// SPEC (not "off") under the bases mask -> rreq, rsel. On a usage error returns false with the message of
// rows_spec.py (the same text, gate R9 (i)).
static bool rows_parse_spec(const std::string& spec, unsigned bases, RowSel& out, std::string& err) {
    rows_clear_all(out.req);
    rows_clear_all(out.sel);
    out.autod.clear();
    bool blank = spec.empty();
    for (char c : spec) if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f') blank = true;
    if (blank) { err = "--rows SPEC must be non-empty and without spaces"; return false; }
    u32 cur[FQ_SELW];
    rows_clear_all(cur);
    size_t start = 0;
    for (int k = 0;; ++k) {
        size_t comma = spec.find(',', start);
        const std::string term = spec.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        const bool neg = !term.empty() && term[0] == '-';
        const std::string atom = neg ? term.substr(1) : term;
        if (atom.empty()) { err = "empty term in --rows " + spec; return false; }
        if (k == 0 && neg) {
            err = "--rows " + spec + " starts with a removal (start from an atom, for example all," + term + ")";
            return false;
        }
        u32 ids[FQ_SELW];
        rows_clear_all(ids);
        int a = -1;
        for (int i = 0; i < FQ_NATOMS; ++i) if (atom == FQ_ATOM_NAME[i]) a = i;
        if (a >= 0) {
            for (int w = 0; w < FQ_SELW; ++w) ids[w] = FQ_ATOM_MASK[a][w];
        } else {
            const int e = rows_label_id(atom);
            if (e < 0) { err = "unknown row atom " + atom; return false; }
            rows_set(ids, e);
            const unsigned supp = FQ_ROW_TABLE[e].supp;
            if (!neg && (supp & bases) != supp) {
                const unsigned miss = supp & ~bases;
                std::string ms;
                int nm = 0;
                for (int j = 0; j < 4; ++j)
                    if ((miss >> j) & 1) { ms += (nm ? ", " : "") + std::to_string(FQ_BASES[j]); ++nm; }
                err = atom + " needs base" + (nm > 1 ? "s " : " ") + ms + ", which --bases " + rows_bases_str(bases) +
                      " turns off";
                return false;
            }
        }
        for (int w = 0; w < FQ_SELW; ++w) cur[w] = neg ? (cur[w] & ~ids[w]) : (cur[w] | ids[w]);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    for (int e = 0; e < FQ_NROWS; ++e) {
        if (!rows_bit(cur, e)) continue;
        rows_set(out.req, e);
        const unsigned supp = FQ_ROW_TABLE[e].supp;
        if ((supp & bases) == supp) rows_set(out.sel, e);
        else out.autod.push_back(e);
    }
    out.n_req = rows_count(out.req);
    out.n_sel = rows_count(out.sel);
    if (out.n_sel == 0) { err = "--rows selects no entry that --bases can compute"; return false; }
    return true;
}

// supported(bases) as an entry set (the invariant rsel == rreq AND supported(bases)).
static void rows_supported(unsigned bases, u32* w) {
    rows_clear_all(w);
    for (int e = 0; e < FQ_NROWS; ++e) {
        const unsigned supp = FQ_ROW_TABLE[e].supp;
        if ((supp & bases) == supp) rows_set(w, e);
    }
}

static std::string rows_labels(const std::vector<int>& ids) {
    std::string s;
    for (size_t i = 0; i < ids.size(); ++i) s += (i ? "," : "") + std::string(FQ_ROW_LABEL[ids[i]]);
    return s.empty() ? "none" : s;
}

// The rowspec mode's line (= rows_spec.py's describe()).
static std::string rows_describe(const RowSel& s) {
    return "rreq=" + rows_mask_hex(s.req) + " rsel=" + rows_mask_hex(s.sel) + " n_req=" + std::to_string(s.n_req) +
           " n_sel=" + std::to_string(s.n_sel) + " auto_deselected=" + rows_labels(s.autod);
}

static FqSel rows_fqsel(const RowSel& s) {
    FqSel f;
    for (int w = 0; w < FQ_SELW; ++w) f.w[w] = s.sel[w];
    f.fam_on = 0;
    for (int e = 0; e < FQ_NROWS; ++e) if (rows_bit(s.sel, e)) f.fam_on |= 1u << FQ_ROW_TABLE[e].family;
    return f;
}

// ------------------------------------------------------------------------------------------------ records
struct RowRec {
    u64 p;
    u32 e;
    int32_t s;
    bool operator<(const RowRec& o) const { return p != o.p ? p < o.p : e < o.e; }
};
static inline RowRec rows_unpack(u64 p, u64 word) {
    RowRec r;
    r.p = p;
    r.e = (u32)(word >> 32);
    r.s = (int32_t)(u32)word;
    return r;
}
static inline bool rows_is_exact(u32 e, long long s) {   // v in X_e
    const FqRow& R = FQ_ROW_TABLE[e];
    return s == (long long)R.ex0 || (R.nex == 2 && s == (long long)R.ex1);
}

// The re-check of one record by its definition (header comment). a <= p < b is the interval of the run.
static bool rows_check_record(const RowRec& r, u64 a, u64 b) {
    if (r.e >= FQ_NROWS) return false;
    const u64 p = r.p;
    if (p < 11 || p < a || p >= b || p >= ((u64)1 << 63)) return false;
    const long long s = r.s;
    const long long half = (long long)((p - 1) / 2);
    if (s > half || s < -half) return false;
    const FqRow& R = FQ_ROW_TABLE[r.e];
    const FqRowDef& D = FQ_ROW_DEF[r.e];
    if (p > (u64)R.pfull) { if ((s < 0 ? -s : s) > (long long)R.L) return false; }
    else if (!rows_is_exact(r.e, s)) return false;
    const u128 m = (u128)p * p;
    const u128 S = s >= 0 ? (u128)s : (u128)p - (u128)(-s);   // s mod p
    const u128 pS = (u128)p * S;                                // < m
    switch (D.type) {
    case 0:   // W
        return slow_powmod((u128)D.a, p - 1, m) == (1 + pS) % m;
    case 1:   // R
        return slow_powmod((u128)D.num, p - 1, m) == slow_mulmod(slow_powmod((u128)D.den, p - 1, m), (1 + pS) % m, m);
    case 3:   // T
        return slow_powmod((u128)D.a, p, m) == ((u128)D.a + pS) % m;
    case 2: {   // sum rows
        u128 x = 0;
        for (int j = 1; j <= 10; ++j) {
            int c = D.lambda[j];
            if (!c) continue;
            const u128 t = (slow_powmod((u128)j, p, m) + m - (u128)j % m) % m;
            for (; c > 0; --c) x = slow_addmod(x, t, m);
            for (; c < 0; ++c) x = slow_addmod(x, (m - t) % m, m);
        }
        return x == pS;
    }
    }
    return false;
}

// Re-check of the sorted list over nth host threads: contiguous equal parts, verdicts in a slice each (the output
// does not depend on the thread count).
static void rows_check_all(const std::vector<RowRec>& recs, u64 a, u64 b, int nth, std::vector<char>& ok) {
    ok.assign(recs.size(), 0);
    const size_t n = recs.size();
    if (!n) return;
    if (nth < 1) nth = 1;
    if ((size_t)nth > n) nth = (int)n;
    auto work = [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; ++i) ok[i] = rows_check_record(recs[i], a, b) ? 1 : 0;
    };
    if (nth == 1) { work(0, n); return; }
    std::vector<std::thread> th;
    for (int t = 0; t < nth; ++t) th.emplace_back(work, n * t / nth, n * (t + 1) / nth);
    for (auto& t : th) t.join();
}

// Checksum term of one record: fq_mulmod61(p mod M61, ((e + 1) << 32) | (u32)s), summed mod M61.
static inline u64 rows_cs_term(const RowRec& r) {
    const u64 key = ((u64)(r.e + 1) << 32) | (u64)(u32)r.s;   // < 2^40 < M61
    return fq_mulmod61(r.p % FQ_M61, key);
}

// ------------------------------------------------------------------------------------------------ records file
// Opens FILE for appending. If its last byte is not a newline (a torn line), appends a newline and the marker line
// "REPAIR_TORN_LINE run=<run> t=<iso>" (fsynced) and sets repaired. Returns nullptr on failure.
static FILE* rows_open_records(const std::string& path, const std::string& run, const std::string& iso, int& repaired) {
    repaired = 0;
    struct stat st0;
    if (stat(path.c_str(), &st0) == 0 && !S_ISREG(st0.st_mode)) return nullptr;
    const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return nullptr;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return nullptr; }
    if (st.st_size > 0) {
        char c = 0;
        if (pread(fd, &c, 1, st.st_size - 1) != 1) { close(fd); return nullptr; }
        if (c != '\n') {
            const std::string fix = "\nREPAIR_TORN_LINE run=" + run + " t=" + iso + "\n";
            if (write(fd, fix.data(), fix.size()) != (ssize_t)fix.size() || fsync(fd) != 0) { close(fd); return nullptr; }
            repaired = 1;
        }
    }
    FILE* f = fdopen(fd, "a");
    if (!f) close(fd);
    return f;
}

// ------------------------------------------------------------------------------------------------ overlap guard
// First line [a', b') of lines that intersects some todo interval [a, b) with (a', b') != (a, b); returns false if
// none. lines: every well-formed done line of the journal (any selection, rows or not).
static bool rows_partial_overlap(const std::vector<std::pair<u64, u64>>& todo,
                                 std::vector<std::pair<u64, u64>> lines, std::pair<u64, u64>& hit) {
    std::sort(lines.begin(), lines.end());
    lines.erase(std::unique(lines.begin(), lines.end()), lines.end());
    // prefix maximum of b' over the lines sorted by a', so the scan for a todo interval stops early
    std::vector<u64> pmax(lines.size());
    for (size_t i = 0; i < lines.size(); ++i) pmax[i] = std::max(i ? pmax[i - 1] : 0, lines[i].second);
    bool found = false;
    for (auto& t : todo) {
        // lines with a' < b are a prefix; walk it backwards while some earlier line can still reach past a
        size_t j = (size_t)(std::lower_bound(lines.begin(), lines.end(), std::make_pair(t.second, (u64)0)) - lines.begin());
        while (j > 0) {
            --j;
            if (pmax[j] <= t.first) break;   // no line at or before j reaches past a
            const auto& L = lines[j];
            if (L.second > t.first && L != t) {
                if (!found || L < hit) hit = L;
                found = true;
            }
        }
    }
    return found;
}

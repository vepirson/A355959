// fqgpu.cu - GPU searcher (and, built with -DEMU, its CPU emulator) for the primes p with (p+k)^(p-1) == 1 (mod p^2),
// k = 2..10 (OEIS A355959 to A355965, and k = 3, 4), written 2026-12-10 as a port of fqfamily
// (public_a355959/src/fqfamily.cpp). For p >= 11 the test is k^p == k + p (mod p^2) with k^p for k = 4, 6, 8, 9, 10
// derived from 2^p, 3^p, 5^p, 7^p mod p^2. p <= 7 is decided on the host by the definition. DESIGN.md has the plan.
//
// Modes:
//   fqgpu search   --lo A --hi B --journal F --hits F [--bases 2357|2|3|23|... (default 2357)] [--interval L]
//                  [--device G] [--threads N (emulator)] [--tpb T] [--grid N] [--seg-kb K] [--chunk-log2 C]
//                  [--batch-chunks G] [--qsmall Q] [--qmed Q] [--prepattern 0|1] [--progress-s S] [--plan-only]
//                  [--fault-kind miss|residue|dropseg|dropk --fault-p P --fault-k K --fault-base B] (red arms only)
//       Journal: one JSON line per interval [a, b) (fqfamily grammar plus "bases" and "device"), hits file (one
//       line per hit), progress lines on stdout. Every hit is re-checked on the host by the definition.
//       Exit codes: 0 done, 2 usage or journal locked, 3 slow-path mismatch, 4 I/O error, 5 device error.
//   fqgpu residues --lo A --hi B   prints "p r2 r3 r5 r7 r4 r6 r8 r9 r10" (k^p mod p^2) per prime, checksums on stderr.
//   fqgpu list     < file          the same for every number read (p = 2 or odd 3 <= p < 2^63), in input order;
//                                  11 <= p < 2^60 on the device, the others by the host slow path.
//   fqgpu rowtest ...              gates R0 / R0b of the rows add-on (src/rows_test.hpp, PLAN_ROWS_V2 section 8).
//   fqgpu rowspec --rows SPEC [--bases B]   the selection masks of SPEC (rows add-on, = scripts/rows_spec.py).
//   rows add-on options of search (PLAN_ROWS_V2 5.1, default --rows off = the frozen program): --rows SPEC
//                  [--records F (default <journal>.records)] [--rows-filter 0|1|2] [--rows-host-threads N]
//                  [--fault-kind rowval|rowmiss|recdrop|rowmargin|selleak --fault-row LABEL --fault-p P]
//       Records file (one line per record, re-checked by the definition), journal keys rows .. rows_mismatch,
//       exit 5 also for the residue guard and the selection guard (src/rows_host.hpp, src/kernels_rows.cuh).
// Numbers accept 123, 1e11, 2^60 forms. B <= 2^60 in search and residues.
// Verification discipline: exact integer arithmetic; gates E1..E8 on the emulator (scripts/gates_emu.sh) against
// Python pow, fqfamily and the independent checker; every hit re-checked by the definition.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <functional>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include "kernels.cuh"
#include "host_slow.hpp"
// rows add-on (PLAN_ROWS_V2, 2026-12-12): k_power_rows<MASK> and the host side (selection, re-check, records file)
#include "kernels_rows.cuh"
#include "rows_host.hpp"

// ------------------------------------------------------------------------------------------------- utilities
static bool parse_num(const char* s, u64& out) {   // digits | digits e digits | digits ^ digits, exact
    const char* sep = nullptr;
    for (const char* c = s; *c; ++c) if (*c == 'e' || *c == 'E' || *c == '^') { sep = c; break; }
    auto parse_digits = [](const char* b, const char* e, u64& v) {
        if (b == e) return false;
        u128 acc = 0;
        for (const char* c = b; c < e; ++c) {
            if (*c < '0' || *c > '9') return false;
            acc = acc * 10 + (u64)(*c - '0');
            if (acc > (u128)UINT64_MAX) return false;
        }
        v = (u64)acc;
        return true;
    };
    if (!sep) return parse_digits(s, s + strlen(s), out);
    u64 base, ex;
    if (!parse_digits(s, sep, base) || !parse_digits(sep + 1, s + strlen(s), ex)) return false;
    u128 acc = (*sep == '^') ? 1 : base;
    u64 mult = (*sep == '^') ? base : 10;
    for (u64 i = 0; i < ex; ++i) { acc *= mult; if (acc > (u128)UINT64_MAX) return false; }
    out = (u64)acc;
    return true;
}

static std::string iso_now() {
    time_t t = time(nullptr);
    struct tm g;
    gmtime_r(&t, &g);
    char b[32];
    strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", &g);
    return b;
}

static double wall_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// SHA-256 (FIPS 180-4) of a file: the build tag is the first 16 hex digits of the sha256 of /proc/self/exe.
static std::string sha256_file_hex(const char* path) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    auto ror = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    auto block = [&](const unsigned char* p) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t)p[4 * i] << 24) | ((uint32_t)p[4 * i + 1] << 16) | ((uint32_t)p[4 * i + 2] << 8) | p[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t t1 = hh + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            uint32_t t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };
    FILE* f = fopen(path, "rb");
    if (!f) return "unknown";
    std::vector<unsigned char> buf(1 << 16);
    unsigned char tail[128];
    uint64_t len = 0;
    size_t r, keep = 0;
    while ((r = fread(buf.data(), 1, buf.size(), f)) > 0) {
        len += r;
        size_t i = 0;
        while (keep > 0 && i < r && keep < 64) tail[keep++] = buf[i++];
        if (keep == 64) { block(tail); keep = 0; }
        for (; i + 64 <= r; i += 64) block(buf.data() + i);
        while (i < r) tail[keep++] = buf[i++];
    }
    bool err = ferror(f);
    fclose(f);
    if (err) return "unknown";
    uint64_t bits = len * 8;
    tail[keep++] = 0x80;
    size_t total = (keep <= 56) ? 64 : 128;
    while (keep < total - 8) tail[keep++] = 0;
    for (int i = 7; i >= 0; --i) tail[keep++] = (unsigned char)(bits >> (8 * i));
    block(tail);
    if (total == 128) block(tail + 64);
    char out[65];
    for (int i = 0; i < 8; ++i) snprintf(out + 8 * i, 9, "%08x", h[i]);
    return std::string(out, 64);
}

static u64 isqrt64(u64 x) {   // floor(sqrt(x)), exact
    if (x < 2) return x;
    u64 r = (u64)1 << ((fq_bitlen64(x) + 1) / 2);
    for (;;) {
        u64 y = (r + x / r) / 2;
        if (y >= r) return r;
        r = y;
    }
}

static std::vector<uint32_t> odd_primes_upto(u64 lim) {   // odd primes 3 <= q <= lim (lim < 2^32)
    std::vector<uint32_t> out;
    if (lim < 3) return out;
    u64 n = (lim - 1) / 2;   // index i -> 2i + 3
    std::vector<u64> comp((n + 63) / 64, 0);
    for (u64 i = 0; i < n; ++i) {
        if ((comp[i >> 6] >> (i & 63)) & 1) continue;
        u64 q = 2 * i + 3;
        if (q * q <= lim)
            for (u64 j = (q * q - 3) / 2; j < n; j += q) comp[j >> 6] |= (u64)1 << (j & 63);
        out.push_back((uint32_t)q);
    }
    return out;
}

// ------------------------------------------------------------------------------------------------- options
struct Opts {
    std::string mode;
    u64 lo = 0, hi = 0, interval = 0;   // interval 0 = default: 10^9 wide below 10^12, 10^10 above
    std::string journal, hits;
    unsigned bases = 15;                // bit 0 = 2, bit 1 = 3, bit 2 = 5, bit 3 = 7
    int device = 0;
    int threads = 4;                    // emulator OS threads
    u64 tpb = 256, grid = 0, seg_kb = 32, chunk_log2 = 25, batch_chunks = 0, qsmall = 1024, qmed = 0;
    int prepattern = 1;
    double progress_s = 600;
    FqFault fault = {0, 2, 0, 0};
    bool plan_only = false;
    // rows add-on (PLAN_ROWS_V2 5.1): --rows off (the default) is the frozen program
    std::string rows = "off", records, fault_row;
    bool rows_on = false, rows_opt = false;   // rows_opt: some rows option was given (refused outside search)
    int rows_filter = 1, rows_host_threads = 4;
    FqRowFault rfault = {FQ_RF_NONE, 0, -1, 0};
    RowSel rsel;
};

static void die(const char* msg) {
    fprintf(stderr, "fqgpu: %s\n", msg);
    exit(2);
}

static std::string bases_str(unsigned m) {
    std::string s;
    if (m & 1) s += "2";
    if (m & 2) s += "3";
    if (m & 4) s += "5";
    if (m & 8) s += "7";
    return s;
}
static bool parse_bases(const std::string& s, unsigned& m) {   // canonical order, each base once, non-empty
    static const char* full = "2357";
    m = 0;
    size_t pos = 0;
    for (char c : s) {
        const char* f = strchr(full + pos, c);
        if (!c || !f) return false;
        pos = (size_t)(f - full) + 1;
        m |= 1u << (f - full);
    }
    return m != 0;
}

static const char* fault_name(int k) {
    switch (k) {
    case 0: return "none";
    case 1: return "miss";
    case 2: return "residue";
    case 3: return "dropseg";
    case 4: return "dropk";
    }
    return "?";
}

static Opts parse_args(int argc, char** argv) {
    Opts o;
    if (argc < 2) die("usage: fqgpu search|residues|list [options]");
    o.mode = argv[1];
    u64 fault_base = 2;
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        auto val = [&]() -> const char* { if (i + 1 >= argc) die("missing option value"); return argv[++i]; };
        auto num = [&]() -> u64 { u64 v; if (!parse_num(val(), v)) die("bad number"); return v; };
        if (k == "--lo") o.lo = num();
        else if (k == "--hi") o.hi = num();
        else if (k == "--interval") o.interval = num();
        else if (k == "--journal") o.journal = val();
        else if (k == "--hits") o.hits = val();
        else if (k == "--bases") { if (!parse_bases(val(), o.bases)) die("--bases must be a non-empty subsequence of 2357"); }
        else if (k == "--device") o.device = (int)num();
        else if (k == "--threads") o.threads = (int)num();
        else if (k == "--tpb") o.tpb = num();
        else if (k == "--grid") o.grid = num();
        else if (k == "--seg-kb") o.seg_kb = num();
        else if (k == "--chunk-log2") o.chunk_log2 = num();
        else if (k == "--batch-chunks") o.batch_chunks = num();
        else if (k == "--qsmall") o.qsmall = num();
        else if (k == "--qmed") o.qmed = num();
        else if (k == "--prepattern") o.prepattern = (int)num();
        else if (k == "--progress-s") o.progress_s = (double)num();
        else if (k == "--fault-kind") {
            std::string f = val();
            if (f == "miss") o.fault.kind = 1;
            else if (f == "residue") o.fault.kind = 2;
            else if (f == "dropseg") o.fault.kind = 3;
            else if (f == "dropk") o.fault.kind = 4;
            else if (f == "rowval") { o.rfault.kind = FQ_RF_ROWVAL; o.rows_opt = true; }
            else if (f == "rowmiss") { o.rfault.kind = FQ_RF_ROWMISS; o.rows_opt = true; }
            else if (f == "recdrop") { o.rfault.kind = FQ_RF_RECDROP; o.rows_opt = true; }
            else if (f == "rowmargin") { o.rfault.kind = FQ_RF_ROWMARGIN; o.rows_opt = true; }
            else if (f == "selleak") { o.rfault.kind = FQ_RF_SELLEAK; o.rows_opt = true; }
            else die("unknown fault kind (miss, residue, dropseg, dropk, rowval, rowmiss, recdrop, rowmargin, selleak)");
        }
        else if (k == "--fault-p") o.fault.p = num();
        else if (k == "--fault-k") o.fault.k = (unsigned)num();
        else if (k == "--fault-base") fault_base = num();
        else if (k == "--plan-only") o.plan_only = true;
        else if (k == "--rows") { o.rows = val(); o.rows_opt = true; }
        else if (k == "--records") { o.records = val(); o.rows_opt = true; }
        else if (k == "--rows-filter") { o.rows_filter = (int)num(); o.rows_opt = true; }
        else if (k == "--rows-host-threads") { o.rows_host_threads = (int)num(); o.rows_opt = true; }
        else if (k == "--fault-row") { o.fault_row = val(); o.rows_opt = true; }
        else die(("unknown option " + k).c_str());
    }
    if (o.fault.kind && o.rfault.kind) die("one --fault-kind per run");
    if (o.threads < 1 || o.threads > 64) die("--threads must be 1..64");
    if (o.tpb < 64 || o.tpb > FQ_TPB_MAX || (o.tpb & (o.tpb - 1))) die("--tpb must be a power of two in 64..1024");
    if (o.seg_kb < 1 || o.seg_kb > 96 || (o.seg_kb & (o.seg_kb - 1))) die("--seg-kb must be a power of two in 1..64");
    if (o.chunk_log2 < 16 || o.chunk_log2 > 32) die("--chunk-log2 must be 16..32");
    if (o.seg_kb * 8192 > ((u64)1 << o.chunk_log2)) die("a segment (8192 * seg_kb odd numbers) must fit in a chunk");
    if (o.prepattern != 0 && o.prepattern != 1) die("--prepattern must be 0 or 1");
    if (o.fault.k < 2 || o.fault.k > 10) die("--fault-k must be 2..10");
    if (fault_base == 2) o.fault.base_idx = 0;
    else if (fault_base == 3) o.fault.base_idx = 1;
    else if (fault_base == 5) o.fault.base_idx = 2;
    else if (fault_base == 7) o.fault.base_idx = 3;
    else die("--fault-base must be 2, 3, 5 or 7");
    emu_threads = o.threads;
    // rows add-on (PLAN_ROWS_V2 5.1 to 5.3): search mode only, --rows off is the frozen program
    if (o.rows_opt && o.mode != "search")
        die("the rows options (--rows, --records, --rows-filter, --rows-host-threads, --fault-row and the row fault "
            "kinds) are for the search mode only");
    const bool rows_extra = !o.records.empty() || o.rows_filter != 1 || o.rows_host_threads != 4 ||
                            !o.fault_row.empty() || o.rfault.kind;
    if (o.mode == "search" && o.rows == "off" && rows_extra)
        die("--records, --rows-filter, --rows-host-threads and the row faults need --rows SPEC (not off)");
    if (o.mode == "search" && o.rows != "off") {
        std::string err;
        if (!rows_parse_spec(o.rows, o.bases, o.rsel, err)) die(err.c_str());
        o.rows_on = true;
        if (o.rows_filter < 0 || o.rows_filter > 2) die("--rows-filter must be 0, 1 or 2");
        if (o.rows_host_threads < 1 || o.rows_host_threads > 64) die("--rows-host-threads must be 1..64");
        if (o.records.empty()) o.records = o.journal + ".records";
        if (!o.fault_row.empty() && !o.rfault.kind) die("--fault-row needs a row fault kind (rowval, rowmiss, rowmargin, selleak)");
        if (o.rfault.kind) {
            o.rfault.p = o.fault.p;
            if (o.rfault.kind != FQ_RF_RECDROP) {
                if (o.fault_row.empty()) die("this row fault kind needs --fault-row LABEL");
                const int e = rows_label_id(o.fault_row);
                if (e < 0) die(("unknown --fault-row " + o.fault_row).c_str());
                o.rfault.entry = (u32)e;
                o.rfault.cls = o.rfault.kind == FQ_RF_ROWMARGIN ? (int)FQ_ROW_TABLE[e].cls : -1;
                const bool in = rows_bit(o.rsel.sel, e);
                if (o.rfault.kind == FQ_RF_SELLEAK && in)
                    die(("--fault-kind selleak needs a --fault-row outside the selection, " + o.fault_row + " is selected").c_str());
                if (o.rfault.kind != FQ_RF_SELLEAK && !in)
                    die(("--fault-row " + o.fault_row + " is not in the selection (rsel)").c_str());
            } else if (!o.fault_row.empty()) die("--fault-kind recdrop takes no --fault-row (it drops every record of --fault-p)");
            if (o.rfault.kind != FQ_RF_ROWMARGIN && o.rfault.p == 0) die("this row fault kind needs --fault-p P");
            if (o.rfault.kind == FQ_RF_ROWMARGIN && o.rows_filter == 0) die("--fault-kind rowmargin needs --rows-filter 1 or 2");
        }
    }
    return o;
}

// ------------------------------------------------------------------------------------------------- engine
struct IntervalOut {
    u64 primes = 0, slow_mismatch = 0;
    u64 rs[4] = {0, 0, 0, 0};
    std::vector<u64> hk[11];
    std::vector<std::string> hit_lines;
    // rows add-on: the device's records (p, (e << 32) | (u32)s) in buffer order, primes that took the exact path,
    // residue guard count and its smallest prime
    std::vector<RowRec> recs;
    u64 rx = 0, rbad = 0, rbad_p = UINT64_MAX, rexact = 0;
};

// Per prime callback (residues and list modes): p and the four canonical residues (bases 2, 3, 5, 7).
typedef std::function<void(u64, const u128*)> DumpFn;

static const u32 HITCAP = 65536;
static const u32 RECCAP = 1u << 22;   // records per batch (64 MB on the device and the host, PLAN_ROWS_V2 4.3)

struct Engine {
    const Opts* o = nullptr;
    std::vector<uint32_t> base;     // odd primes up to isqrt(hi - 1)
    u32* d_base = nullptr;
    u32* d_pat = nullptr;
    u32* d_bits = nullptr;
    u32* d_tilecnt = nullptr;
    u64* d_tileoff = nullptr;
    u64* d_primes = nullptr;
    u64 primes_cap = 0;
    u64* d_dump = nullptr;
    u64 dump_cap = 0;
    u64* d_rspart = nullptr;
    u64* d_hitbuf = nullptr;
    u32* d_hitcnt = nullptr;
    u64 C = 0, S = 0, G = 0, T = 0, grid = 0;
    std::vector<u32> h_tilecnt;
    std::vector<u64> h_tileoff;
    double t_sieve = 0, t_count = 0, t_scatter = 0, t_power = 0;
    std::string devname;
    int sm_count = 0;
    // rows add-on (only allocated with --rows on)
    FqRow* d_table = nullptr;
    u64* d_rec = nullptr;
    u32* d_reccnt = nullptr;
    u64* d_rxpart = nullptr;
    u32* d_rbad = nullptr;
    u64* d_rbadp = nullptr;
    IntervalOut* cur = nullptr;   // the interval being computed (running answer of the progress lines)

    void init(const Opts* opts, u64 top) {
        o = opts;
#ifndef EMU
        FQ_CK(cudaSetDevice(o->device));
        cudaDeviceProp prop;
        FQ_CK(cudaGetDeviceProperties(&prop, o->device));
        devname = prop.name;
        sm_count = prop.multiProcessorCount;
#else
        devname = "emulator";
        sm_count = o->threads;
#endif
        C = (u64)1 << o->chunk_log2;
        S = o->seg_kb * 8192;
        T = o->tpb;
#ifdef EMU
        G = o->batch_chunks ? o->batch_chunks : 4;
        grid = o->grid ? o->grid : 16;
#else
        G = o->batch_chunks ? o->batch_chunks : 64;
        grid = o->grid ? o->grid : (u64)16 * (u64)sm_count;
        if (S / 8 > 48 * 1024)
            FQ_CK(cudaFuncSetAttribute(k_sieve_seg, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(S / 8)));
#endif
        base = odd_primes_upto(top >= 2 ? isqrt64(top - 1) : 0);
        d_base = dev_alloc<u32>(base.size());
        h2d(d_base, base.data(), base.size());
        // pattern: bit i = 1 iff 2 (i mod 15015) + 1 is prime to 3, 5, 7, 11, 13
        std::vector<u32> pat(FQ_PAT_WORDS, 0);
        for (u32 i = 0; i < 32 * FQ_PAT_WORDS; ++i) {
            u64 n = 2 * (u64)(i % FQ_PAT_PERIOD) + 1;
            if (n % 3 && n % 5 && n % 7 && n % 11 && n % 13) pat[i >> 5] |= 1u << (i & 31);
        }
        d_pat = dev_alloc<u32>(FQ_PAT_WORDS);
        h2d(d_pat, pat.data(), pat.size());
        d_bits = dev_alloc<u32>(G * C / 32);
        u64 maxtiles = (G * C / 32 + T - 1) / T;
        d_tilecnt = dev_alloc<u32>(maxtiles);
        d_tileoff = dev_alloc<u64>(maxtiles);
        h_tilecnt.resize(maxtiles);
        h_tileoff.resize(maxtiles);
        d_rspart = dev_alloc<u64>(4 * grid);
        d_hitbuf = dev_alloc<u64>(2 * (u64)HITCAP);
        d_hitcnt = dev_alloc<u32>(1);
        if (o->rows_on) {
            d_table = dev_alloc<FqRow>(FQ_NROWS);
            h2d(d_table, FQ_ROW_TABLE, FQ_NROWS);
            d_rec = dev_alloc<u64>(2 * (u64)RECCAP);
            d_reccnt = dev_alloc<u32>(1);
            d_rxpart = dev_alloc<u64>(grid);
            d_rbad = dev_alloc<u32>(1);
            d_rbadp = dev_alloc<u64>(1);
        }
    }

    void ensure_primes(u64 n, bool dump) {
        if (n > primes_cap) {
            dev_free(d_primes);
            primes_cap = n + n / 8 + 1024;
            d_primes = dev_alloc<u64>(primes_cap);
        }
        if (dump && 8 * n > dump_cap) {
            dev_free(d_dump);
            dump_cap = 8 * (n + n / 8 + 1024);
            d_dump = dev_alloc<u64>(dump_cap);
        }
    }

    // Power kernel for n primes already in d_primes. Returns the hits (p, mask) and adds the checksums to rs.
    template <int MASK, bool DUMP>
    void power_t(u64 n, u64* rs, std::vector<std::pair<u64, unsigned>>& hits, u64 pgrid) {
        void (*kp)(const u64*, u64, u64*, u64*, u32*, u32, u64*, FqFault) = k_power<MASK, DUMP>;
        u64* dp = d_primes;
        u64* drs = d_rspart;
        u64* dhb = d_hitbuf;
        u32* dhc = d_hitcnt;
        u64* dd = d_dump;
        FqFault f = o->fault;
        FQ_LAUNCH(kp, (unsigned)pgrid, (unsigned)T, 0, dp, n, drs, dhb, dhc, HITCAP, dd, f);
        (void)rs; (void)hits;
    }
    void power(unsigned mask, bool dump, u64 n, u64* rs, std::vector<std::pair<u64, unsigned>>& hits) {
        if (n == 0) return;
        u64 pgrid = (n + T - 1) / T;
        if (pgrid > grid) pgrid = grid;
        dev_zero(d_hitcnt, 1);
        switch (mask * 2 + (dump ? 1 : 0)) {
#define FQ_CASE(M) case 2 * M: power_t<M, false>(n, rs, hits, pgrid); break; \
                   case 2 * M + 1: power_t<M, true>(n, rs, hits, pgrid); break;
            FQ_CASE(1) FQ_CASE(2) FQ_CASE(3) FQ_CASE(4) FQ_CASE(5) FQ_CASE(6) FQ_CASE(7) FQ_CASE(8)
            FQ_CASE(9) FQ_CASE(10) FQ_CASE(11) FQ_CASE(12) FQ_CASE(13) FQ_CASE(14) FQ_CASE(15)
#undef FQ_CASE
        default: die("internal: bad bases mask");
        }
        dev_sync();
        std::vector<u64> part(4 * pgrid);
        d2h(part.data(), d_rspart, part.size());
        for (u64 b = 0; b < pgrid; ++b)
            for (int j = 0; j < 4; ++j) rs[j] = fq_add61(rs[j], part[4 * b + j]);
        u32 nh = 0;
        d2h(&nh, d_hitcnt, 1);
        if (nh > HITCAP) {
            fprintf(stderr, "fqgpu: hit buffer overflow (%u hits in one batch, capacity %u), exit 5\n", nh, HITCAP);
            exit(5);
        }
        std::vector<u64> hb(2 * (size_t)nh);
        d2h(hb.data(), d_hitbuf, hb.size());
        for (u32 i = 0; i < nh; ++i) hits.push_back({hb[2 * i], (unsigned)hb[2 * i + 1]});
    }

    // rows add-on (PLAN_ROWS_V2 4.1): the same as power() for DUMP = false with k_power_rows<MASK>, plus the records,
    // the exact-path count and the residue guard of the batch, appended to out.
    template <int MASK>
    void power_rows_t(u64 n, u64 pgrid) {
        void (*kp)(const u64*, u64, u64*, u64*, u32*, u32, FqFault, const FqRow*, int, FqSel, FqRowFault, u64*, u32*,
                   u32, u64*, u32*, u64*) = k_power_rows<MASK>;
        u64* dp = d_primes;
        u64* drs = d_rspart;
        u64* dhb = d_hitbuf;
        u32* dhc = d_hitcnt;
        FqFault f = o->fault;
        const FqRow* dt = d_table;
        int fm = o->rows_filter;
        FqSel sel = rows_fqsel(o->rsel);
        FqRowFault rf = o->rfault;
        u64* drec = d_rec;
        u32* drc = d_reccnt;
        u64* drx = d_rxpart;
        u32* drb = d_rbad;
        u64* drbp = d_rbadp;
        FQ_LAUNCH(kp, (unsigned)pgrid, (unsigned)T, 0, dp, n, drs, dhb, dhc, HITCAP, f, dt, fm, sel, rf, drec, drc,
                  RECCAP, drx, drb, drbp);
    }
    void power_rows(unsigned mask, u64 n, u64* rs, std::vector<std::pair<u64, unsigned>>& hits, IntervalOut& out) {
        if (n == 0) return;
        u64 pgrid = (n + T - 1) / T;
        if (pgrid > grid) pgrid = grid;
        dev_zero(d_hitcnt, 1);
        dev_zero(d_reccnt, 1);
        dev_zero(d_rbad, 1);
        const u64 umax = UINT64_MAX;
        h2d(d_rbadp, &umax, 1);
        switch (mask) {
#define FQ_RCASE(M) case M: power_rows_t<M>(n, pgrid); break;
            FQ_RCASE(1) FQ_RCASE(2) FQ_RCASE(3) FQ_RCASE(4) FQ_RCASE(5) FQ_RCASE(6) FQ_RCASE(7) FQ_RCASE(8)
            FQ_RCASE(9) FQ_RCASE(10) FQ_RCASE(11) FQ_RCASE(12) FQ_RCASE(13) FQ_RCASE(14) FQ_RCASE(15)
#undef FQ_RCASE
        default: die("internal: bad bases mask");
        }
        dev_sync();
        std::vector<u64> part(4 * pgrid);
        d2h(part.data(), d_rspart, part.size());
        for (u64 b = 0; b < pgrid; ++b)
            for (int j = 0; j < 4; ++j) rs[j] = fq_add61(rs[j], part[4 * b + j]);
        u32 nh = 0;
        d2h(&nh, d_hitcnt, 1);
        if (nh > HITCAP) {
            fprintf(stderr, "fqgpu: hit buffer overflow (%u hits in one batch, capacity %u), exit 5\n", nh, HITCAP);
            exit(5);
        }
        std::vector<u64> hb(2 * (size_t)nh);
        d2h(hb.data(), d_hitbuf, hb.size());
        for (u32 i = 0; i < nh; ++i) hits.push_back({hb[2 * i], (unsigned)hb[2 * i + 1]});
        u32 nr = 0;
        d2h(&nr, d_reccnt, 1);
        if (nr > RECCAP) {
            fprintf(stderr, "fqgpu: record buffer overflow (%u records in one batch, capacity %u), exit 5\n", nr, RECCAP);
            exit(5);
        }
        std::vector<u64> rb(2 * (size_t)nr);
        d2h(rb.data(), d_rec, rb.size());
        for (u32 i = 0; i < nr; ++i) {
            const RowRec r = rows_unpack(rb[2 * i], rb[2 * i + 1]);
            out.recs.push_back(r);
            if (r.e < FQ_NROWS && rows_is_exact(r.e, r.s)) out.rexact++;
        }
        std::vector<u64> rxp(pgrid);
        d2h(rxp.data(), d_rxpart, pgrid);
        for (u64 b = 0; b < pgrid; ++b) out.rx += rxp[b];
        u32 rb_n = 0;
        u64 rb_p = 0;
        d2h(&rb_n, d_rbad, 1);
        d2h(&rb_p, d_rbadp, 1);
        out.rbad += rb_n;
        if (rb_n && rb_p < out.rbad_p) out.rbad_p = rb_p;
    }

    // Processes [a, b) with the bases mask; per-prime dump callback if dfn (residues mode, all bases).
    // progress(batch_end) is called after each batch.
    void run(u64 a, u64 b, unsigned mask, IntervalOut& out, const DumpFn* dfn,
             const std::function<void(u64, u64)>& progress) {
        out = IntervalOut();
        cur = &out;
        const unsigned kmask = fq_kmask_of(mask);
        std::vector<std::pair<u64, unsigned>> hits;
        // host: p = 2, 3, 5, 7 by the slow path and the definition
        if (!(o->fault.kind == 3 && o->fault.p < 11)) {
            for (u64 p : {2, 3, 5, 7}) {
                if (p < a || p >= b) continue;
                u128 r[4];
                host_slow_residues(p, r);
                for (int j = 0; j < 4; ++j) if (!((mask >> j) & 1)) r[j] = 0;
                if (o->fault.kind == 2 && p == o->fault.p) r[o->fault.base_idx] ^= 1;
                out.primes++;
                for (int j = 0; j < 4; ++j)
                    if ((mask >> j) & 1) out.rs[j] = fq_add61(out.rs[j], fq_mulmod61(host_mod61(r[j]), p % FQ_M61));
                if (dfn) { (*dfn)(p, r); continue; }
                unsigned h = host_hits(p, r, kmask);
                if (o->fault.kind == 1 && p == o->fault.p) h ^= 1u << o->fault.k;
                if (o->fault.kind == 4) h &= ~(1u << o->fault.k);
                h &= kmask;
                if (h) hits.push_back({p, h});
            }
        }
        u64 s0 = std::max<u64>(a, 11);
        if (!(s0 & 1)) ++s0;
        if (s0 < b) {
            const u64 nodd = (b - s0 + 1) / 2;
            const u64 qlim = isqrt64(b - 1);
            const u32 nused = (u32)(std::upper_bound(base.begin(), base.end(), (uint32_t)std::min<u64>(qlim, 0xffffffffu)) - base.begin());
            auto idx_above = [&](u64 q) {   // first index with base[k] > q, at most nused
                u32 k = (u32)(std::upper_bound(base.begin(), base.end(), (uint32_t)std::min<u64>(q, 0xffffffffu)) - base.begin());
                return std::min(k, nused);
            };
            const u32 kfirst = o->prepattern ? idx_above(13) : 0;
            u32 nsmall = std::max(kfirst, idx_above(o->qsmall - 1));
            if (nsmall - kfirst > FQ_MAXSMALL) die("--qsmall too large (more than 1024 small primes)");
            const u64 qmed = o->qmed ? o->qmed : 2 * S;
            const u32 nmed = std::max(nsmall, idx_above(qmed));
            for (u64 off = 0; off < nodd; off += G * C) {
                const u64 lo = s0 + 2 * off;
                const u64 nvalid = std::min(G * C, nodd - off);
                const u64 nch = (nvalid + C - 1) / C;
                const u64 nwords = (nvalid + 31) / 32, ntiles = (nwords + T - 1) / T;
                double t0 = wall_s();
                {
                    u32* bits = d_bits;
                    const u32* db = d_base;
                    const u32* pat = o->prepattern ? d_pat : nullptr;
                    FqFault f = o->fault;
                    u32 swords = (u32)(S / 32);
                    FQ_LAUNCH(k_sieve_seg, (unsigned)grid, (unsigned)T, (size_t)(S / 8), bits, lo, nvalid, swords, db,
                              kfirst, nsmall, nmed, pat, f);
                    if (nused > nmed) {
                        u64 Cc = C;
                        u32 nc = (u32)nch;
                        FQ_LAUNCH(k_sieve_large, (unsigned)grid, (unsigned)T, 0, bits, lo, nvalid, Cc, nc, db, nmed, nused);
                    }
                    dev_sync();
                }
                double t1 = wall_s();
                {
                    const u32* bits = d_bits;
                    u32* tc = d_tilecnt;
                    FQ_LAUNCH(k_count, (unsigned)grid, (unsigned)T, 0, bits, nwords, ntiles, tc);
                    dev_sync();
                    d2h(h_tilecnt.data(), d_tilecnt, ntiles);
                }
                u64 total = 0;
                for (u64 t = 0; t < ntiles; ++t) { h_tileoff[t] = total; total += h_tilecnt[t]; }
                ensure_primes(total, dfn != nullptr);
                double t2 = wall_s();
                {
                    h2d(d_tileoff, h_tileoff.data(), ntiles);
                    const u32* bits = d_bits;
                    const u64* to = d_tileoff;
                    u64* pr = d_primes;
                    FQ_LAUNCH(k_scatter, (unsigned)grid, (unsigned)T, 0, bits, nwords, ntiles, to, lo, pr);
                    dev_sync();
                }
                double t3 = wall_s();
                if (o->rows_on && !dfn) power_rows(mask, total, out.rs, hits, out);
                else power(mask, dfn != nullptr, total, out.rs, hits);
                double t4 = wall_s();
                t_sieve += t1 - t0; t_count += t2 - t1; t_scatter += t3 - t2; t_power += t4 - t3;
                out.primes += total;
                if (dfn && total) {
                    std::vector<u64> ps(total), dm(8 * total);
                    d2h(ps.data(), d_primes, total);
                    d2h(dm.data(), d_dump, 8 * total);
                    for (u64 i = 0; i < total; ++i) {
                        u128 r[4];
                        for (int j = 0; j < 4; ++j) r[j] = ((u128)dm[8 * i + 2 * j + 1] << 64) | dm[8 * i + 2 * j];
                        (*dfn)(ps[i], r);
                    }
                }
                progress(std::min<u64>(lo + 2 * nvalid, b), out.primes);
            }
        }
        // every hit re-checked by the definition on the host
        std::sort(hits.begin(), hits.end());
        for (auto& ph : hits) {
            for (unsigned k = 2; k <= 10; ++k) {
                if (!((ph.second >> k) & 1)) continue;
                const u64 p = ph.first;
                const bool ok = host_definition(p, k);
                char line[256];
                snprintf(line, sizeof line, "%s k=%u p=%" PRIu64 " target=p+k slowcheck=%s t=%s",
                         ok ? "HIT" : "HIT_REJECTED_BY_SLOW_PATH", k, p, ok ? "ok" : "FAIL", iso_now().c_str());
                out.hit_lines.push_back(line);
                if (ok) out.hk[k].push_back(p);
                else out.slow_mismatch++;
            }
        }
        for (unsigned k = 2; k <= 10; ++k) std::sort(out.hk[k].begin(), out.hk[k].end());
    }
};

// ------------------------------------------------------------------------------------------------- journal
// Strict parser, the fqfamily grammar (flat object, keys [a-z0-9_]+ each at most once, unsigned integers without
// leading zeros and < 2^64, digits.digits decimals, ASCII strings without quote, backslash or brace, arrays of
// unsigned integers, nothing after the closing brace), plus the string key "bases" (absent = "2357", the fqfamily
// journals). Any deviation = malformed (never coverage).
static const char* FAM_KS[9] = {"2", "3", "4", "5", "6", "7", "8", "9", "10"};
struct JLine {
    u64 a = 0, b = 0, primes = 0, fault = 0, slow_mismatch = 0, kmin = 0, kmax = 0;
    std::string target, engine, status, bases = "2357";
    // rows add-on (PLAN_ROWS_V2 5.5): kept for the resume rule with --rows on, ignored with --rows off
    std::string rows, rreq, rsel;
    bool has_rows = false, has_rreq = false, has_rsel = false, has_rbad = false, has_rmm = false;
    u64 rbad = 0, rows_mismatch = 0;
};
static bool parse_digits_at(const std::string& s, size_t& i, u64& v) {
    size_t i0 = i;
    u128 acc = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        acc = acc * 10 + (u64)(s[i] - '0');
        if (acc > (u128)UINT64_MAX) return false;
        ++i;
    }
    if (i == i0) return false;
    if (s[i0] == '0' && i - i0 > 1) return false;
    v = (u64)acc;
    return true;
}
static int fam_key_kind(const std::string& key) {   // 1 integer, 2 array of integers, 0 other
    if (key == "a" || key == "b" || key == "primes" || key == "fault" || key == "slow_mismatch" || key == "kmin" ||
        key == "kmax" || key == "rs2" || key == "rs3" || key == "rs5" || key == "rs7" || key == "device") return 1;
    for (auto k : FAM_KS) {
        if (key == std::string("n") + k) return 1;
        if (key == std::string("h") + k) return 2;
    }
    return 0;
}
static bool parse_jline(const std::string& s, JLine& L) {
    const size_t n = s.size();
    if (n < 2 || s[0] != '{' || s[n - 1] != '}') return false;
    std::vector<std::string> seen;
    std::vector<std::pair<std::string, u64>> ints, alen;
    unsigned have = 0;
    size_t i = 1;
    for (;;) {
        if (i >= n || s[i] != '"') return false;
        size_t k0 = ++i;
        while (i < n && ((s[i] >= 'a' && s[i] <= 'z') || (s[i] >= '0' && s[i] <= '9') || s[i] == '_')) ++i;
        if (i >= n || s[i] != '"' || i == k0) return false;
        std::string key = s.substr(k0, i - k0);
        if (++i >= n || s[i] != ':') return false;
        ++i;
        for (auto& x : seen) if (x == key) return false;
        seen.push_back(key);
        const int kind = fam_key_kind(key);
        if (i < n && s[i] == '"') {
            size_t v0 = ++i;
            while (i < n && s[i] != '"' && s[i] != '\\' && s[i] != '{' && s[i] != '}' && (unsigned char)s[i] >= 0x20 &&
                   (unsigned char)s[i] < 0x80) ++i;
            if (i >= n || s[i] != '"' || kind) return false;
            std::string v = s.substr(v0, i - v0);
            ++i;
            if (key == "target") { L.target = v; have |= 1; }
            else if (key == "engine") { L.engine = v; have |= 2; }
            else if (key == "status") { L.status = v; have |= 4; }
            else if (key == "bases") { L.bases = v; unsigned m; if (!parse_bases(v, m)) return false; }
            else if (key == "rows") { L.rows = v; L.has_rows = true; }
            else if (key == "rreq") { L.rreq = v; L.has_rreq = true; }
            else if (key == "rsel") { L.rsel = v; L.has_rsel = true; }
        } else if (i < n && s[i] == '[') {
            if (kind == 1) return false;
            ++i;
            u64 cnt = 0;
            if (i < n && s[i] == ']') ++i;
            else for (;;) {
                u64 d;
                if (!parse_digits_at(s, i, d)) return false;
                ++cnt;
                if (i < n && s[i] == ',') { ++i; continue; }
                if (i < n && s[i] == ']') { ++i; break; }
                return false;
            }
            if (kind == 2) alen.push_back({key.substr(1), cnt});
        } else {
            u64 v;
            if (!parse_digits_at(s, i, v)) return false;
            if (i < n && s[i] == '.') {
                if (kind) return false;
                size_t d0 = ++i;
                while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
                if (i == d0) return false;
            } else if (kind == 2) return false;
            else if (key == "rbad") { L.rbad = v; L.has_rbad = true; }
            else if (key == "rows_mismatch") { L.rows_mismatch = v; L.has_rmm = true; }
            if (kind == 1) ints.push_back({key, v});
        }
        if (i < n && s[i] == ',') { ++i; continue; }
        if (i == n - 1 && s[i] == '}') break;
        return false;
    }
    if (have != 7) return false;
    auto geti = [&](const std::string& k, u64& v) {
        for (auto& x : ints) if (x.first == k) { v = x.second; return true; }
        return false;
    };
    for (const char* k : {"a", "b", "primes", "fault", "kmin", "kmax", "rs2", "rs3", "rs5", "rs7"}) {
        u64 v;
        if (!geti(k, v)) return false;
    }
    geti("a", L.a); geti("b", L.b); geti("primes", L.primes); geti("fault", L.fault); geti("kmin", L.kmin);
    geti("kmax", L.kmax);
    geti("slow_mismatch", L.slow_mismatch);
    for (auto k : FAM_KS) {
        u64 nk;
        if (!geti(std::string("n") + k, nk)) return false;
        bool found = false;
        for (auto& x : alen) if (x.first == k) { found = true; if (x.second != nk) return false; }
        if (!found) return false;
    }
    return true;
}

// Merged [a, b) already done: well-formed newline-terminated lines with status done, fault 0, target p+k, kmin 2,
// kmax 10, a real engine, and bases containing the run's bases.
// rows add-on (PLAN_ROWS_V2 5.2): with rows (non-null), a line is coverage only if, in addition, its "rows" equals
// FQ_ROWS_ID, rbad = 0, rows_mismatch = 0, its rreq / rsel are well-formed with rsel == rreq AND supported(bases of the
// line), and its rsel holds the run's rsel (superset). donelines (non-null) receives every well-formed line with
// status "done" (any selection, rows or not), for the partial-overlap guard.
static std::vector<std::pair<u64, u64>> journal_done(const std::string& path, unsigned mask, u64& accepted,
                                                     u64& ignored, u64& malformed, const RowSel* rows = nullptr,
                                                     std::vector<std::pair<u64, u64>>* donelines = nullptr) {
    std::vector<std::pair<u64, u64>> iv;
    accepted = ignored = malformed = 0;
    FILE* f = fopen(path.c_str(), "r");
    if (!f) return iv;
    char* buf = nullptr;
    size_t cap = 0;
    ssize_t len;
    while ((len = getline(&buf, &cap, f)) > 0) {
        if (buf[len - 1] != '\n') { malformed++; continue; }
        std::string line(buf, (size_t)len - 1);
        JLine L;
        if (!parse_jline(line, L)) { malformed++; continue; }
        unsigned lm = 0;
        parse_bases(L.bases, lm);
        bool ok = L.status == "done" && L.fault == 0 && L.target == "p+k" && L.kmin == 2 && L.kmax == 10 &&
                  L.engine != "none" && L.a < L.b && (lm & mask) == mask;
        if (donelines && L.status == "done") donelines->push_back({L.a, L.b});
        if (ok && rows) {
            u32 lreq[FQ_SELW], lsel[FQ_SELW], sup[FQ_SELW];
            bool rok = L.has_rows && L.rows == FQ_ROWS_ID && L.has_rbad && L.rbad == 0 && L.has_rmm &&
                       L.rows_mismatch == 0 && L.has_rreq && L.has_rsel && rows_hex_parse(L.rreq, lreq) &&
                       rows_hex_parse(L.rsel, lsel);
            if (rok) {
                rows_supported(lm, sup);
                for (int w = 0; w < FQ_SELW; ++w)
                    if (lsel[w] != (lreq[w] & sup[w]) || (lsel[w] & rows->sel[w]) != rows->sel[w]) rok = false;
            }
            ok = rok;
        }
        if (ok) { iv.push_back({L.a, L.b}); accepted++; }
        else ignored++;
    }
    free(buf);
    fclose(f);
    std::sort(iv.begin(), iv.end());
    std::vector<std::pair<u64, u64>> merged;
    for (auto& x : iv) {
        if (!merged.empty() && x.first <= merged.back().second) merged.back().second = std::max(merged.back().second, x.second);
        else merged.push_back(x);
    }
    return merged;
}

static bool covered(const std::vector<std::pair<u64, u64>>& merged, u64 a, u64 b) {
    auto it = std::upper_bound(merged.begin(), merged.end(), std::make_pair(a, UINT64_MAX));
    if (it == merged.begin()) return false;
    --it;
    return it->first <= a && b <= it->second;
}

static std::string hits_json(const IntervalOut& out) {
    std::string s;
    for (unsigned k = 2; k <= 10; ++k) s += ",\"n" + std::to_string(k) + "\":" + std::to_string(out.hk[k].size());
    for (unsigned k = 2; k <= 10; ++k) {
        s += ",\"h" + std::to_string(k) + "\":[";
        for (size_t j = 0; j < out.hk[k].size(); ++j) s += (j ? "," : "") + std::to_string(out.hk[k][j]);
        s += "]";
    }
    return s;
}

// ------------------------------------------------------------------------------------------------- modes
static const u64 HI_MAX = (u64)1 << 60;

static int mode_search(const Opts& o) {
    if (o.hi <= o.lo) die("need --lo < --hi");
    if (o.hi > HI_MAX) die("--hi must be <= 2^60 (the device chains need p < 2^60)");
    if (o.journal.empty() || o.hits.empty()) die("search needs --journal and --hits");
    std::string run_id = iso_now() + "-" + std::to_string((long)getpid());
    signal(SIGXFSZ, SIG_IGN);
    struct stat jst;
    if (stat(o.journal.c_str(), &jst) == 0 && !S_ISREG(jst.st_mode)) die("--journal must be a regular file");

    int journal_repaired = 0;
    FILE* fj = nullptr;
    if (!o.plan_only) {
        std::string lockp = o.journal + ".lock";
        int lfd = open(lockp.c_str(), O_RDWR | O_CREAT, 0644);
        if (lfd < 0) die("cannot open the journal lock file");
        if (flock(lfd, LOCK_EX | LOCK_NB) != 0) {
            fprintf(stderr, "fqgpu: journal %s is locked by another running process (flock on %s, released by the "
                    "kernel when that process exits); not starting\n", o.journal.c_str(), lockp.c_str());
            exit(2);
        }
        int jfd = open(o.journal.c_str(), O_RDWR | O_CREAT | O_APPEND, 0644);
        if (jfd < 0) die("cannot open the journal");
        struct stat st;
        if (fstat(jfd, &st) != 0) die("cannot stat the journal");
        if (st.st_size > 0) {
            char c = 0;
            if (pread(jfd, &c, 1, st.st_size - 1) != 1) die("cannot read the journal's last byte");
            if (c != '\n') {
                if (write(jfd, "\n", 1) != 1 || fsync(jfd) != 0) die("cannot terminate the journal's torn last line");
                journal_repaired = 1;
            }
        }
        fj = fdopen(jfd, "a");
        if (!fj) die("cannot open the journal stream");
    }
    const std::string build = sha256_file_hex("/proc/self/exe").substr(0, 16);
    const std::string engine = std::string("fqgpu-") + FQ_BUILD_KIND;
    const std::string bstr = bases_str(o.bases);

    u64 acc_lines, ign_lines, bad_lines;
    std::vector<std::pair<u64, u64>> donelines;   // rows add-on: every well-formed done line (partial-overlap guard)
    auto done = journal_done(o.journal, o.bases, acc_lines, ign_lines, bad_lines, o.rows_on ? &o.rsel : nullptr,
                             o.rows_on ? &donelines : nullptr);
    const u64 T12 = 1000000000000ull;
    std::vector<std::pair<u64, u64>> todo;
    u64 skipped_range = 0, planned = 0;
    for (u64 a = o.lo; a < o.hi;) {
        u64 w = o.interval ? o.interval : (a >= T12 ? 10000000000ull : 1000000000ull);
        u64 b = (o.hi - a > w) ? a + w : o.hi;
        if (!o.interval && a < T12 && b > T12) b = T12;
        if (covered(done, a, b)) skipped_range += b - a;
        else todo.push_back({a, b});
        planned++;
        a = b;
    }
    const u64 total_range = o.hi - o.lo;
    std::string ivs = o.interval ? std::to_string(o.interval) : std::string("default(10^9 below 10^12, 10^10 above)");

    // rows add-on (PLAN_ROWS_V2 5.2): the partial-overlap guard, before anything is computed or written
    if (o.rows_on) {
        std::pair<u64, u64> ov;
        if (rows_partial_overlap(todo, donelines, ov)) {
            printf("STOP --rows run would partially overlap journal line [%" PRIu64 ", %" PRIu64 "): use the same "
                   "interval grid or a separate journal\n", ov.first, ov.second);
            fflush(stdout);
            return 2;
        }
    }
    FILE* fr = nullptr;   // rows add-on: the records file
    int records_repaired = 0;
    if (o.rows_on && !o.plan_only) {
        fr = rows_open_records(o.records, run_id, iso_now(), records_repaired);
        if (!fr) die("cannot open the records file (--records)");
    }
    std::string rows_start;
    if (o.rows_on)
        rows_start = " rows=" + o.rows + " rows_id=" FQ_ROWS_ID " n_req=" + std::to_string(o.rsel.n_req) + " n_sel=" +
                     std::to_string(o.rsel.n_sel) + " auto_deselected=" + std::to_string(o.rsel.autod.size()) +
                     " rreq=" + rows_mask_hex(o.rsel.req) + " rsel=" + rows_mask_hex(o.rsel.sel);

    double t0 = wall_s();
    Engine E;
    if (!o.plan_only) E.init(&o, o.hi);
    double t_setup = wall_s() - t0;
    printf("START run=%s mode=search family k=2..10 target=p+k bases=%s engine=%s device=%d (%s, %d SM) build=%s "
           "lo=%" PRIu64 " hi=%" PRIu64 " interval=%s tpb=%" PRIu64 " grid=%" PRIu64 " seg_kb=%" PRIu64
           " chunk_log2=%" PRIu64 " batch_chunks=%" PRIu64 " qsmall=%" PRIu64 " qmed=%" PRIu64 " prepattern=%d"
           " emu_threads=%d fault=%s fault_p=%" PRIu64 " fault_k=%u fault_base=%u journal_repaired=%d%s\n",
           run_id.c_str(), bstr.c_str(), engine.c_str(), o.device, E.devname.c_str(), E.sm_count, build.c_str(), o.lo,
           o.hi, ivs.c_str(), o.tpb, E.grid, o.seg_kb, o.chunk_log2, E.G, o.qsmall, o.qmed ? o.qmed : 2 * E.S,
           o.prepattern, o.threads, fault_name(o.fault.kind), o.fault.p, o.fault.k, (unsigned)FQ_BASES[o.fault.base_idx],
           journal_repaired, rows_start.c_str());
    if (o.rows_on) {
        static const char* rfn[] = {"none", "rowval", "rowmiss", "recdrop", "rowmargin", "selleak"};
        if (!o.rsel.autod.empty()) printf("ROWS deselected by --bases: %s\n", rows_labels(o.rsel.autod).c_str());
        printf("ROWS records=%s rows_filter=%d rows_host_threads=%d row_fault=%s fault_row=%s fault_p=%" PRIu64
               " records_repaired=%d\n", o.records.c_str(), o.rows_filter, o.rows_host_threads, rfn[o.rfault.kind],
               o.fault_row.empty() ? "none" : o.fault_row.c_str(), o.rfault.p, records_repaired);
    }
    if (journal_repaired)
        printf("REPAIR the journal did not end with a newline (torn last line): one newline appended, the torn line "
               "stays in the file as a malformed line and its range is recomputed\n");
    if (records_repaired)
        printf("REPAIR the records file did not end with a newline (torn last line): a newline and the marker line "
               "REPAIR_TORN_LINE appended, the torn line stays in the file\n");
    printf("SETUP base_primes=%zu (<= %" PRIu64 ") and device buffers in %.2fs; journal lines accepted=%" PRIu64
           " ignored=%" PRIu64 " malformed=%" PRIu64 "; intervals planned=%" PRIu64 " todo=%zu, skipped range=%" PRIu64
           " of %" PRIu64 "\n", E.base.size(), isqrt64(o.hi - 1), t_setup, acc_lines, ign_lines, bad_lines, planned,
           todo.size(), skipped_range, total_range);
    if (bad_lines)
        printf("WARNING %" PRIu64 " malformed journal line(s): never counted as coverage, their ranges are recomputed\n",
               bad_lines);
    fflush(stdout);
    if (o.plan_only) {
        for (auto& x : todo) printf("PLAN %" PRIu64 " %" PRIu64 "\n", x.first, x.second);
        printf("RESULT: plan only: %zu intervals to do, %" PRIu64 " of %" PRIu64 " range already journaled, nothing "
               "computed or written.\n", todo.size(), skipped_range, total_range);
        return 0;
    }
    FILE* fh = fopen(o.hits.c_str(), "a");
    if (!fh) die("cannot open the hits file");

    u64 range_done = 0, primes_done = 0, hits_done = 0, mismatches = 0;
    int last_pct = -1;
    const double tw0 = wall_s();
    double last_line = tw0;
    std::vector<std::pair<unsigned, u64>> all_hits;
    int stop = 0;
    size_t ndone = 0;
    u64 cur_a = o.lo;
    // rows add-on: totals of this run (records that passed the re-check, exact ones, primes on the exact path, residue
    // guard count, rejected records)
    u64 rec_done = 0, rexact_done = 0, rx_done = 0, rbad_done = 0, rmm_done = 0;
    auto report = [&](const char* tag, u64 pos, u64 extra_range, u64 extra_primes, bool inside) {
        double el = wall_s() - tw0;
        u64 rd = range_done + extra_range, pd = primes_done + extra_primes;
        double frac = (double)(skipped_range + rd) / (double)total_range;
        double eta = rd ? el * (double)(total_range - skipped_range - rd) / (double)rd : -1;
        std::string rows_tail;
        if (o.rows_on) {   // the running answer (PLAN_ROWS_V2 5.5), the current interval's device records included
            const IntervalOut* c = (inside && E.cur) ? E.cur : nullptr;
            rows_tail = " records=" + std::to_string(rec_done + (c ? c->recs.size() : 0)) +
                        " exact=" + std::to_string(rexact_done + (c ? c->rexact : 0)) +
                        " rx_primes=" + std::to_string(rx_done + (c ? c->rx : 0)) +
                        " rbad=" + std::to_string(rbad_done + (c ? c->rbad : 0));
        }
        printf("%s %5.1f%% position=%" PRIu64 " range_done=%" PRIu64 "/%" PRIu64 " primes=%" PRIu64
               " rate=%.0f/s elapsed=%.0fs eta=%.0fs hits=%" PRIu64 " slow_mismatch=%" PRIu64
               " phases_s sieve=%.1f count=%.1f scatter=%.1f power=%.1f%s\n",
               tag, 100.0 * frac, pos, skipped_range + rd, total_range, pd, el > 0 ? pd / el : 0.0, el, eta, hits_done,
               mismatches, E.t_sieve, E.t_count, E.t_scatter, E.t_power, rows_tail.c_str());
        fflush(stdout);
        last_line = wall_s();
    };
    std::function<void(u64, u64)> progress = [&](u64 pos, u64 pc) {
        u64 extra = pos - cur_a;
        int pct = (int)(100.0 * (double)(skipped_range + range_done + extra) / (double)total_range);
        if (pct > last_pct) { last_pct = pct; report("PROGRESS", pos, extra, pc, true); }
        else if (wall_s() - last_line >= o.progress_s) report("HEARTBEAT", pos, extra, pc, true);
    };
    for (auto& iv : todo) {
        const u64 a = iv.first, b = iv.second;
        cur_a = a;
        std::string ts = iso_now();
        double w0 = wall_s();
        IntervalOut out;
        E.run(a, b, o.bases, out, nullptr, progress);
        double wall = wall_s() - w0;
        std::string te = iso_now();
        u64 nh = 0;
        for (unsigned k = 2; k <= 10; ++k) nh += out.hk[k].size();
        const char* failed = nullptr;
        // rows add-on (PLAN_ROWS_V2 5.4): sort, selection guard, re-check by the definitions, counts and checksum,
        // records file (written and fsynced before the hits file and the journal line)
        u64 rn = 0, rnf[4] = {0, 0, 0, 0}, rnx = 0, rcs = 0, rmm = 0;
        std::string rows_keys;
        if (o.rows_on) {
            std::vector<RowRec>& R = out.recs;
            std::sort(R.begin(), R.end());
            for (auto& r : R)
                if (r.e >= FQ_NROWS || !rows_bit(o.rsel.sel, (int)r.e)) {
                    fflush(stdout);
                    fprintf(stderr, "fqgpu: record of entry %s at p=%" PRIu64 " outside the selection (device error), "
                            "exit 5\n", r.e < FQ_NROWS ? FQ_ROW_LABEL[r.e] : "(bad id)", r.p);
                    exit(5);
                }
            std::vector<char> okv;
            rows_check_all(R, a, b, o.rows_host_threads, okv);
            for (size_t i = 0; i < R.size(); ++i) {
                const RowRec& r = R[i];
                const FqRow& T = FQ_ROW_TABLE[r.e];
                const bool ex = rows_is_exact(r.e, r.s);
                char line[256];
                if (okv[i]) {
                    rn++;
                    rnf[T.family]++;
                    if (ex) rnx++;
                    rcs = fq_add61(rcs, rows_cs_term(r));
                    snprintf(line, sizeof line, "NEAR p=%" PRIu64 " row=%s L=%u v=%d exact=%d run=%s ok", r.p,
                             FQ_ROW_LABEL[r.e], T.L, (int)r.s, ex ? 1 : 0, run_id.c_str());
                } else {
                    rmm++;
                    snprintf(line, sizeof line, "NEAR_REJECTED_BY_SLOW_PATH p=%" PRIu64 " row=%s L=%u v=%d run=%s FAIL",
                             r.p, FQ_ROW_LABEL[r.e], T.L, (int)r.s, run_id.c_str());
                    printf("%s\n", line);
                }
                if (o.rfault.kind == FQ_RF_RECDROP && r.p == o.rfault.p) continue;   // positive control (5.3)
                if (fprintf(fr, "%s\n", line) < 0) failed = "records file";
            }
            if (!R.empty() && (fflush(fr) != 0 || fsync(fileno(fr)) != 0)) failed = "records file";
            for (size_t i = 0; i < R.size(); ++i)
                if (okv[i] && rows_is_exact(R[i].e, R[i].s))
                    printf("ROWHIT row=%s p=%" PRIu64 " v=%d interval=[%" PRIu64 ",%" PRIu64 ")\n", FQ_ROW_LABEL[R[i].e],
                           R[i].p, (int)R[i].s, a, b);
            fflush(stdout);
            rows_keys = ",\"rows\":\"" FQ_ROWS_ID "\",\"rreq\":\"" + rows_mask_hex(o.rsel.req) + "\",\"rsel\":\"" +
                        rows_mask_hex(o.rsel.sel) + "\",\"rn\":" + std::to_string(rn) + ",\"rnw\":" +
                        std::to_string(rnf[0]) + ",\"rnr\":" + std::to_string(rnf[1]) + ",\"rns\":" +
                        std::to_string(rnf[2]) + ",\"rnt\":" + std::to_string(rnf[3]) + ",\"rnx\":" +
                        std::to_string(rnx) + ",\"rcs\":" + std::to_string(rcs) + ",\"rxp\":" + std::to_string(out.rx) +
                        ",\"rbad\":" + std::to_string(out.rbad) + ",\"rows_mismatch\":" + std::to_string(rmm);
        }
        for (auto& hl : out.hit_lines) {
            if (fprintf(fh, "%s interval=[%" PRIu64 ",%" PRIu64 ") bases=%s run=%s build=%s\n", hl.c_str(), a, b,
                        bstr.c_str(), run_id.c_str(), build.c_str()) < 0) failed = "hits file";
            printf("%s\n", hl.c_str());
        }
        if (!out.hit_lines.empty()) {
            if (fflush(fh) != 0 || fsync(fileno(fh)) != 0) failed = "hits file";
            fflush(stdout);
        }
        if (!failed) {
            if (fprintf(fj,
                        "{\"a\":%" PRIu64 ",\"b\":%" PRIu64 ",\"primes\":%" PRIu64 "%s,\"rs2\":%" PRIu64 ",\"rs3\":%" PRIu64
                        ",\"rs5\":%" PRIu64 ",\"rs7\":%" PRIu64 ",\"slow_mismatch\":%" PRIu64 ",\"wall_s\":%.3f,"
                        "\"t_start\":\"%s\",\"t_end\":\"%s\",\"engine\":\"%s\",\"build\":\"%s\",\"target\":\"p+k\","
                        "\"kmin\":2,\"kmax\":10,\"bases\":\"%s\",\"device\":%d,\"fault\":%d,\"seg_kb\":%" PRIu64
                        "%s,\"run\":\"%s\",\"status\":\"%s\"}\n",
                        a, b, out.primes, hits_json(out).c_str(), out.rs[0], out.rs[1], out.rs[2], out.rs[3],
                        out.slow_mismatch, wall, ts.c_str(), te.c_str(), engine.c_str(), build.c_str(), bstr.c_str(),
                        o.device, (o.fault.kind || o.rfault.kind) ? 1 : 0, o.seg_kb, rows_keys.c_str(), run_id.c_str(),
                        (out.slow_mismatch || rmm || out.rbad) ? "mismatch" : "done") < 0 ||
                fflush(fj) != 0 || fsync(fileno(fj)) != 0)
                failed = "journal";
        }
        if (failed) {
            int e = errno;
            printf("FATAL I/O error on the %s (errno %d: %s) after computing [%" PRIu64 ", %" PRIu64 "): no further "
                   "intervals, exit 4, this interval is not journaled as done and is recomputed on resume\n",
                   failed, e, strerror(e), a, b);
            fflush(stdout);
            stop = 4;
            break;
        }
        for (unsigned k = 2; k <= 10; ++k) for (u64 h : out.hk[k]) all_hits.push_back({k, h});
        primes_done += out.primes;
        hits_done += nh;
        mismatches += out.slow_mismatch;
        range_done += b - a;
        ndone++;
        cur_a = b;
        rec_done += rn;
        rexact_done += rnx;
        rx_done += out.rx;
        rbad_done += out.rbad;
        rmm_done += rmm;
        if (out.slow_mismatch) {
            printf("STOP slow-path mismatch in [%" PRIu64 ", %" PRIu64 "): the device reported a hit that the definition "
                   "rejects, the interval is journaled with status mismatch (not coverage), exit 3\n", a, b);
            fflush(stdout);
            stop = 3;
        }
        if (rmm) {   // rows add-on (5.4 step 3)
            printf("STOP slow-path mismatch of %" PRIu64 " record(s) in [%" PRIu64 ", %" PRIu64 "): the device reported "
                   "a record that the definition rejects (NEAR_REJECTED_BY_SLOW_PATH in the records file), the interval "
                   "is journaled with status mismatch (not coverage), exit 3\n", rmm, a, b);
            fflush(stdout);
            stop = 3;
        }
        if (out.rbad) {   // rows add-on (5.4 step 5): device error, exit 5 even when a mismatch also occurred
            printf("STOP residue guard: %" PRIu64 " prime(s) in [%" PRIu64 ", %" PRIu64 ") gave t_b >= p (first p=%" PRIu64
                   "): residues not canonical, the interval is journaled with status mismatch (not coverage), exit 5\n",
                   out.rbad, a, b, out.rbad_p);
            fflush(stdout);
            stop = 5;
        }
        if (stop) break;
        int pct = (int)(100.0 * (double)(skipped_range + range_done) / (double)total_range);
        if (pct > last_pct) { last_pct = pct; report("PROGRESS", b, 0, 0, false); }
        else if (wall_s() - last_line >= o.progress_s) report("HEARTBEAT", b, 0, 0, false);
    }
    report("FINAL", cur_a, 0, 0, false);
    {
        FILE* st = fopen("/proc/self/status", "r");
        char ln[256];
        std::string mem;
        while (st && fgets(ln, sizeof ln, st))
            if (!strncmp(ln, "VmPeak:", 7) || !strncmp(ln, "VmHWM:", 6)) { ln[strcspn(ln, "\n")] = 0; mem += std::string(" ") + ln; }
        if (st) fclose(st);
        printf("MEMORY%s\n", mem.c_str());
    }
    if (fclose(fj) != 0 && stop != 4) { printf("FATAL I/O error closing the journal, exit 4\n"); stop = 4; }
    if (fclose(fh) != 0 && stop != 4) { printf("FATAL I/O error closing the hits file, exit 4\n"); stop = 4; }
    if (fr && fclose(fr) != 0 && stop != 4) { printf("FATAL I/O error closing the records file, exit 4\n"); stop = 4; }
    std::sort(all_hits.begin(), all_hits.end());
    std::string hs;
    for (size_t j = 0; j < all_hits.size(); ++j)
        hs += (j ? ", " : "") + std::string("k") + std::to_string(all_hits[j].first) + ":" + std::to_string(all_hits[j].second);
    const double el = wall_s() - tw0;
    std::string rows_res;
    if (o.rows_on)
        rows_res = "; rows " + o.rows + " (" + std::to_string(o.rsel.n_sel) + " entries, table " FQ_ROWS_ID "): " +
                   std::to_string(rec_done) + " records (" + std::to_string(rexact_done) + " exact) in " + o.records;
    printf("RESULT: searched %zu of %zu planned intervals of [%" PRIu64 ", %" PRIu64 ") this run (%" PRIu64
           " range skipped as already journaled), %" PRIu64 " primes tested for bases %s in %.1f s (%.0f primes/s), "
           "hits this run: [%s], slow-path mismatches: %" PRIu64 "%s%s. Coverage must be read from the journal by the "
           "checker, not from this line.\n",
           ndone, todo.size(), o.lo, o.hi, skipped_range, primes_done, bstr.c_str(), el, el > 0 ? primes_done / el : 0.0,
           hs.c_str(), mismatches, rows_res.c_str(),
           stop == 4 ? "; STOPPED by an I/O error (exit 4)" : stop == 3 ? "; STOPPED by a slow-path mismatch (exit 3)" :
           stop == 5 ? "; STOPPED by the residue guard (exit 5)" : "");
    fflush(stdout);
    return stop;
}

static void print_residue_line(u64 p, const u128* r) {
    u128 d[11];
    if (p <= 7) host_derived_direct(p, d);
    else host_derived(p, r, d);
    d[2] = r[0]; d[3] = r[1]; d[5] = r[2]; d[7] = r[3];
    printf("%" PRIu64, p);
    for (int k : {2, 3, 5, 7, 4, 6, 8, 9, 10}) printf(" %s", u128_str(d[k]).c_str());
    putchar('\n');
}

static int mode_residues(const Opts& o) {
    if (o.hi <= o.lo || o.hi > HI_MAX) die("need lo < hi <= 2^60");
    Opts oo = o;
    oo.bases = 15;
    Engine E;
    E.init(&oo, oo.hi);
    IntervalOut out;
    DumpFn fn = [](u64 p, const u128* r) { print_residue_line(p, r); };
    E.run(oo.lo, oo.hi, 15, out, &fn, [](u64, u64) {});
    fflush(stdout);
    fprintf(stderr, "residues: primes=%" PRIu64 " rs2=%" PRIu64 " rs3=%" PRIu64 " rs5=%" PRIu64 " rs7=%" PRIu64 "\n",
            out.primes, out.rs[0], out.rs[1], out.rs[2], out.rs[3]);
    return 0;
}

static int mode_list(const Opts& o) {
    std::vector<u64> ps;
    char line[128];
    while (fgets(line, sizeof line, stdin)) {
        char* e = line + strlen(line);
        while (e > line && (e[-1] == '\n' || e[-1] == '\r' || e[-1] == ' ')) *--e = 0;
        if (!*line) continue;
        u64 p;
        if (!parse_num(line, p)) die("bad number in list");
        if (p < 2 || (p != 2 && !(p & 1)) || p >= ((u64)1 << 63)) die("list: need p = 2 or odd 3 <= p < 2^63");
        ps.push_back(p);
    }
    std::vector<u64> dev;
    for (u64 p : ps) if (p >= 11 && p < FQ_DEV_PMAX) dev.push_back(p);
    Opts oo = o;
    oo.fault.kind = 0;
    Engine E;
    E.init(&oo, 0);
    std::vector<u64> dm(8 * dev.size());
    if (!dev.empty()) {
        E.ensure_primes(dev.size(), true);
        h2d(E.d_primes, dev.data(), dev.size());
        u64 rs[4] = {0, 0, 0, 0};
        std::vector<std::pair<u64, unsigned>> hits;
        E.power(15, true, dev.size(), rs, hits);
        d2h(dm.data(), E.d_dump, dm.size());
    }
    size_t j = 0;
    for (u64 p : ps) {
        u128 r[4];
        if (p >= 11 && p < FQ_DEV_PMAX) {
            for (int t = 0; t < 4; ++t) r[t] = ((u128)dm[8 * j + 2 * t + 1] << 64) | dm[8 * j + 2 * t];
            ++j;
        } else host_slow_residues(p, r);
        print_residue_line(p, r);
    }
    return 0;
}

// rows add-on (PLAN_ROWS_V2, 2026-12-12): the test mode of gates R0 / R0b, parsed apart from the frozen options.
#include "rows_test.hpp"

// rows add-on (PLAN_ROWS_V2 5.1): fqgpu rowspec --rows SPEC [--bases B] prints the line of scripts/rows_spec.py
// ("rreq=<hex> rsel=<hex> n_req=<n> n_sel=<n> auto_deselected=<labels>", or "rows=off"), or the usage error and exit 2.
static int mode_rowspec(int argc, char** argv) {
    std::string spec;
    bool have = false;
    unsigned bases = 15;
    for (int i = 2; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--rows" && i + 1 < argc) { spec = argv[++i]; have = true; }
        else if (k == "--bases" && i + 1 < argc) {
            if (!rows_parse_bases(argv[++i], bases)) die("--bases must be a non-empty subsequence of 2357");
        } else die("usage: fqgpu rowspec --rows SPEC [--bases B]");
    }
    if (!have) die("usage: fqgpu rowspec --rows SPEC [--bases B]");
    if (spec == "off") { printf("rows=off\n"); return 0; }
    RowSel s;
    std::string err;
    if (!rows_parse_spec(spec, bases, s, err)) die(err.c_str());
    printf("%s\n", rows_describe(s).c_str());
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "rowtest") return mode_rowtest(argc, argv);
    if (argc >= 2 && std::string(argv[1]) == "rowspec") return mode_rowspec(argc, argv);
    Opts o = parse_args(argc, argv);
    if (o.mode == "search") return mode_search(o);
    if (o.mode == "residues") return mode_residues(o);
    if (o.mode == "list") return mode_list(o);
    die("unknown mode");
}

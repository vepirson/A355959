// emu.hpp - CUDA layer for fqgpu: with -DEMU a CPU emulator of the CUDA constructs the kernels use, without it the
// CUDA runtime. Written for fqgpu (2026-12-10).
//
// Emulator model: a kernel launch runs its blocks on up to emu_threads OS threads (blocks taken from an atomic
// counter). Inside a block every CUDA thread is a fiber (ucontext) with its own stack. __syncthreads() switches back
// to the block scheduler, which resumes every fiber until all of them have reached the barrier, so barrier
// semantics are exact. __shared__ is static thread_local: one OS thread runs one block at a time, its fibers share
// the variable, other OS threads have their own copy. Dynamic shared memory is a per-OS-thread buffer. Atomics are
// GCC __atomic builtins (real atomics: blocks run in parallel). Device memory is host memory.
// Verification discipline: the emulator must be exact (no approximation of any CUDA semantics the kernels rely
// on), it is what every gate runs on.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

typedef uint64_t u64;
typedef uint32_t u32;

#ifdef EMU
#include <ucontext.h>
#include <atomic>
#include <functional>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static thread_local
#define FQ_BUILD_KIND "emu"

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
static thread_local dim3 threadIdx, blockIdx, blockDim, gridDim;
static thread_local unsigned char* emu_dynsmem = nullptr;
#define DYN_SHARED(T, name) T* name = (T*)emu_dynsmem

static inline u64 __umul64hi(u64 a, u64 b) { return (u64)(((unsigned __int128)a * b) >> 64); }
static inline int __popc(unsigned x) { return __builtin_popcount(x); }
static inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
static inline int __clzll(long long x) { return x ? __builtin_clzll((unsigned long long)x) : 64; }
static inline int __ffs(int x) { return __builtin_ffs(x); }
#define FQ_UNROLL
static inline unsigned atomicAdd(unsigned* a, unsigned v) { return __atomic_fetch_add(a, v, __ATOMIC_RELAXED); }
static inline unsigned long long atomicAdd(unsigned long long* a, unsigned long long v) {
    return __atomic_fetch_add(a, v, __ATOMIC_RELAXED);
}
static inline unsigned atomicAnd(unsigned* a, unsigned v) { return __atomic_fetch_and(a, v, __ATOMIC_RELAXED); }

// ---------------------------------------------------------------------------------------------- fibers
static const size_t EMU_STACK = 64 * 1024;
struct EmuFiber {
    ucontext_t ctx;
    int state;   // 0 runnable, 1 waiting at a barrier, 2 finished
};
static thread_local ucontext_t emu_sched_ctx;
static thread_local EmuFiber* emu_fib = nullptr;
static thread_local int emu_cur = 0;
static thread_local const std::function<void()>* emu_body = nullptr;

static void emu_fiber_entry() {
    (*emu_body)();
    emu_fib[emu_cur].state = 2;
    swapcontext(&emu_fib[emu_cur].ctx, &emu_sched_ctx);   // never resumed
}

static inline void __syncthreads() {
    emu_fib[emu_cur].state = 1;
    swapcontext(&emu_fib[emu_cur].ctx, &emu_sched_ctx);
}

static int emu_threads = 4;   // OS threads per launch (option --threads)

// A fresh fiber that starts at emu_fiber_entry (kept out of line: getcontext returns only once here, the fiber is
// entered through makecontext, never through this call site).
static __attribute__((noinline)) void emu_make_fiber(EmuFiber& f, char* stack) {
    getcontext(&f.ctx);
    f.ctx.uc_stack.ss_sp = stack;
    f.ctx.uc_stack.ss_size = EMU_STACK;
    f.ctx.uc_link = nullptr;
    makecontext(&f.ctx, emu_fiber_entry, 0);
    f.state = 0;
}

// Runs grid.x blocks of block.x threads; smem = bytes of dynamic shared memory per block.
static void emu_launch(dim3 grid, dim3 block, size_t smem, const std::function<void()>& body) {
    const unsigned nb = grid.x, nt = block.x;
    std::atomic<unsigned> next{0};
    auto worker = [&]() {
        std::vector<unsigned char> dyn(smem + 16);
        std::vector<char> stacks((size_t)nt * EMU_STACK);
        std::vector<EmuFiber> fib(nt);
        emu_dynsmem = dyn.data();
        emu_fib = fib.data();
        emu_body = &body;
        gridDim = grid;
        blockDim = block;
        for (;;) {
            unsigned bi = next.fetch_add(1);
            if (bi >= nb) break;
            blockIdx = dim3(bi, 0, 0);
            for (unsigned t = 0; t < nt; ++t) emu_make_fiber(fib[t], stacks.data() + (size_t)t * EMU_STACK);
            for (;;) {
                for (unsigned t = 0; t < nt; ++t) {
                    if (fib[t].state != 0) continue;
                    emu_cur = (int)t;
                    threadIdx = dim3(t, 0, 0);
                    swapcontext(&emu_sched_ctx, &fib[t].ctx);
                }
                unsigned waiting = 0, finished = 0;
                for (unsigned t = 0; t < nt; ++t) {
                    if (fib[t].state == 1) waiting++;
                    else if (fib[t].state == 2) finished++;
                }
                if (finished == nt) break;
                if (finished > 0) {
                    fprintf(stderr, "fqgpu emu: __syncthreads reached by %u threads while %u threads of block %u have "
                            "exited (undefined on a GPU)\n", waiting, finished, bi);
                    exit(5);
                }
                for (unsigned t = 0; t < nt; ++t) fib[t].state = 0;   // all at the barrier: release
            }
        }
        emu_fib = nullptr;
        emu_dynsmem = nullptr;
    };
    unsigned nth = (unsigned)emu_threads;
    if (nth > nb) nth = nb;
    if (nth <= 1) { worker(); return; }
    std::vector<std::thread> th;
    for (unsigned i = 0; i < nth; ++i) th.emplace_back(worker);
    for (auto& t : th) t.join();
}

#define FQ_LAUNCH(kern, grid, block, smem, ...) emu_launch(dim3(grid), dim3(block), (smem), [=]() { kern(__VA_ARGS__); })

template <class T> static T* dev_alloc(size_t n) {
    T* p = (T*)calloc(n ? n : 1, sizeof(T));
    if (!p) { fprintf(stderr, "fqgpu emu: out of memory (%zu x %zu bytes)\n", n, sizeof(T)); exit(5); }
    return p;
}
template <class T> static void dev_free(T* p) { free(p); }
template <class T> static void h2d(T* d, const T* h, size_t n) { if (n) memcpy(d, h, n * sizeof(T)); }
template <class T> static void d2h(T* h, const T* d, size_t n) { if (n) memcpy(h, d, n * sizeof(T)); }
template <class T> static void dev_zero(T* d, size_t n) { if (n) memset(d, 0, n * sizeof(T)); }
static inline void dev_sync() {}
static inline void dev_check(const char*) {}

#else   // ------------------------------------------------------------------------------------------- CUDA
#include <cuda_runtime.h>
#define FQ_BUILD_KIND "cuda"
#define FQ_UNROLL _Pragma("unroll")
#define DYN_SHARED(T, name) extern __shared__ __align__(16) unsigned char fq_dyn_smem_[]; T* name = (T*)fq_dyn_smem_

static void fq_cuda_fail(cudaError_t e, const char* where) {
    fprintf(stderr, "fqgpu: CUDA error %s (%s) at %s, exit 5\n", cudaGetErrorName(e), cudaGetErrorString(e), where);
    exit(5);
}
#define FQ_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) fq_cuda_fail(e_, #x); } while (0)
#define FQ_LAUNCH(kern, grid, block, smem, ...) do { kern<<<(grid), (block), (smem)>>>(__VA_ARGS__); \
    FQ_CK(cudaGetLastError()); } while (0)

template <class T> static T* dev_alloc(size_t n) {
    T* p = nullptr;
    FQ_CK(cudaMalloc((void**)&p, (n ? n : 1) * sizeof(T)));
    FQ_CK(cudaMemset(p, 0, (n ? n : 1) * sizeof(T)));
    return p;
}
template <class T> static void dev_free(T* p) { if (p) FQ_CK(cudaFree(p)); }
template <class T> static void h2d(T* d, const T* h, size_t n) {
    if (n) FQ_CK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice));
}
template <class T> static void d2h(T* h, const T* d, size_t n) {
    if (n) FQ_CK(cudaMemcpy(h, d, n * sizeof(T), cudaMemcpyDeviceToHost));
}
template <class T> static void dev_zero(T* d, size_t n) { if (n) FQ_CK(cudaMemset(d, 0, n * sizeof(T))); }
static inline void dev_sync() { FQ_CK(cudaDeviceSynchronize()); }
static inline void dev_check(const char* where) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) fq_cuda_fail(e, where);
}
static int emu_threads = 1;   // unused on the GPU
#endif

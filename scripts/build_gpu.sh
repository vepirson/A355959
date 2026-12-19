#!/bin/bash
# build_gpu.sh - builds the GPU program bin/fqgpu with nvcc (CUDA 11.8 or newer, 12.8 or newer for sm_120) for the architectures given (default: the
# card in the machine, as reported by nvidia-smi, else sm_89), and the emulator bin/fqgpu_emu from the same source
# for the on-card cross-check of the gates.
# Usage: bash scripts/build_gpu.sh [ARCH ...]     e.g. bash scripts/build_gpu.sh 89 90 120
#   89 = RTX 4090 / L40S (CUDA >= 11.8), 90 = H100 (CUDA >= 11.8), 120 = RTX 5090 (CUDA >= 12.8)
# The compiler output with the register and shared-memory use of every kernel (-Xptxas -v) goes to
# bin/ptxas_report.txt.
# Verification discipline: the GPU build and the emulator are compiled from the one file src/fqgpu.cu; the gates
# (README, "Checks") run on the card before any production run.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p bin
ARCHS="$*"
if [ -z "$ARCHS" ]; then
    cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '. ' || true)
    ARCHS=${cc:-89}
fi
GENCODE=""
for a in $ARCHS; do GENCODE="$GENCODE -gencode arch=compute_$a,code=sm_$a"; done
nvcc --version | tail -n 2
echo "nvcc -O3 -std=c++17$GENCODE -Xcompiler -pthread -Xptxas -v -o bin/fqgpu src/fqgpu.cu"
set +e
nvcc -O3 -std=c++17 $GENCODE -Xcompiler -pthread -Xptxas -v -o bin/fqgpu.new src/fqgpu.cu > bin/ptxas_report.txt 2>&1
rc=$?
set -e
grep -E 'error|warning|registers' bin/ptxas_report.txt | head -n 80 || true
if [ $rc != 0 ]; then echo "nvcc FAILED (exit $rc), full output in bin/ptxas_report.txt"; exit 1; fi
mv -f bin/fqgpu.new bin/fqgpu
g++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -DEMU -x c++ -o bin/fqgpu_emu src/fqgpu.cu
sha256sum bin/fqgpu bin/fqgpu_emu
echo "built bin/fqgpu (sm $ARCHS) and bin/fqgpu_emu"

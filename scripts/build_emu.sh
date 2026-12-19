#!/bin/bash
# build_emu.sh - builds the CPU emulator bin/fqgpu_emu from the CUDA source (g++ -DEMU, the same kernels as the GPU
# build) and, when ../public_a355959/src exists next to this folder, the reference CPU program bin/fqfamily_cpu used
# by the gates (fqfamily, the program of the recorded runs to 10^14).
# Needs g++ with C++17 on Linux or WSL (x86-64 with BMI2 and ADX for fqfamily_cpu).
# Usage: bash scripts/build_emu.sh
# Verification discipline: the emulator must be built from exactly the source the GPU build uses (src/fqgpu.cu).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p bin
g++ --version | head -n 1
g++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -DEMU -x c++ -o bin/fqgpu_emu src/fqgpu.cu
sha256sum bin/fqgpu_emu
# rows add-on (PLAN_ROWS_V2, 2026-12-12): the frozen source copy frozen_src/ (sha256-checked against
# frozen_base/SOURCE_SHA256_frozen_fqgpu) is built as bin/fqgpu_emu_frozen, the reference of gate R5.
if [ -d frozen_src ]; then
    sed 's#  src/#  frozen_src/#' frozen_base/SOURCE_SHA256_frozen_fqgpu | sha256sum -c --quiet
    g++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -DEMU -x c++ -o bin/fqgpu_emu_frozen frozen_src/fqgpu.cu
    sha256sum bin/fqgpu_emu_frozen
fi
if [ -f ../public_a355959/src/fqfamily.cpp ]; then
    g++ -O3 -march=native -std=c++17 -pthread -o bin/fqfamily_cpu ../public_a355959/src/fqfamily.cpp
    sha256sum bin/fqfamily_cpu
else
    echo "note: ../public_a355959/src/fqfamily.cpp not found, bin/fqfamily_cpu not built (gates E1, E2, E4 need it)"
fi

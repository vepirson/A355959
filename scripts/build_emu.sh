#!/bin/bash
# build_emu.sh - builds the CPU emulator bin/fqgpu_emu from the CUDA source (g++ -DEMU, the same kernels as the GPU
# build) and, from clones of the two earlier repositories next to this folder, the two reference programs of the gates:
#   ../A355963 (git clone https://github.com/vepirson/A355963 ../A355963): the CPU program fqfamily of the runs to
#              10^14, built as bin/fqfamily_cpu (gates E1, E2, E4)
#   ../A355964 (git clone https://github.com/vepirson/A355964 ../A355964): the unchanged GPU program of the run to
#              10^15, checked against that repository's certificate/SOURCE_SHA256 and built as bin/fqgpu_emu_frozen,
#              the reference of gate R5 (the name "frozen" is the one of the gates and of certificate/BUILD.txt)
# Set FQ_REF_A355963 or FQ_REF_A355964 to use clones elsewhere.
# Needs g++ with C++17 on Linux or WSL (x86-64 with BMI2 and ADX for fqfamily_cpu).
# Usage: bash scripts/build_emu.sh
# Verification discipline: the emulator must be built from exactly the source the GPU build uses (src/fqgpu.cu).
set -euo pipefail
cd "$(dirname "$0")/.."
REF63=${FQ_REF_A355963:-../A355963}
REF64=${FQ_REF_A355964:-../A355964}
mkdir -p bin
g++ --version | head -n 1
g++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -DEMU -x c++ -o bin/fqgpu_emu src/fqgpu.cu
sha256sum bin/fqgpu_emu
if [ -f "$REF64/certificate/SOURCE_SHA256" ]; then
    (cd "$REF64" && sha256sum -c --quiet certificate/SOURCE_SHA256)
    g++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -DEMU -x c++ -o bin/fqgpu_emu_frozen "$REF64/src/fqgpu.cu"
    sha256sum bin/fqgpu_emu_frozen
else
    echo "note: $REF64/certificate/SOURCE_SHA256 not found, bin/fqgpu_emu_frozen not built (gate R5 needs it)"
fi
if [ -f "$REF63/src/fqfamily.cpp" ]; then
    g++ -O3 -march=native -std=c++17 -pthread -o bin/fqfamily_cpu "$REF63/src/fqfamily.cpp"
    sha256sum bin/fqfamily_cpu
else
    echo "note: $REF63/src/fqfamily.cpp not found, bin/fqfamily_cpu not built (gates E1, E2, E4 need it)"
fi

#!/bin/bash
# make_sha256sums.sh - writes certificate/SHA256SUMS for every file of the repository except itself and the paths
# that .gitignore lists (bin/, runs/, __pycache__/, plan_scratch/, the development notes PLAN_ROWS*.md,
# IMPL_STATUS_ROWS.md and CARD_RUNBOOK.md, and the three card helpers scripts/card_*.sh of the family program).
# Usage: bash scripts/make_sha256sums.sh. Check with: sha256sum -c certificate/SHA256SUMS
set -euo pipefail
cd "$(dirname "$0")/.."
find . -type f ! -path './.git/*' ! -path './bin/*' ! -path './runs/*' ! -path '*/__pycache__/*' \
    ! -path './plan_scratch/*' ! -name 'PLAN_ROWS*.md' ! -name IMPL_STATUS_ROWS.md ! -name CARD_RUNBOOK.md \
    ! -path './scripts/card_*.sh' ! -name SHA256SUMS | LC_ALL=C sort | sed 's|^\./||' | xargs sha256sum > certificate/SHA256SUMS
wc -l certificate/SHA256SUMS

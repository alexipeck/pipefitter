#!/usr/bin/env bash
# The performance matrix in docs/benchmarks.md: what each optional cargo feature
# costs per item, first compiled in and not used, then in use.
#
#   scripts/feature_matrix.sh [rounds]     (default 16)
#
# Uses scripts/bench_variants.py, which runs every build once per round in a
# rotating order and includes an A/A row (the baseline against itself): a
# difference inside the A/A spread is noise.
set -euo pipefail
rounds=${1:-16}
cd "$(git rev-parse --show-toplevel)"
export OVERHEAD_ITEMS=${OVERHEAD_ITEMS:-4000000}
all=error-policy,control,epoch-data

echo "== Compiled in, not used (against default features)"
python3 scripts/bench_variants.py --rounds "$rounds" \
  "default=" \
  "error-policy=--features error-policy" \
  "control=--features control" \
  "epoch-data=--features epoch-data" \
  "all-three=--features $all" \
  "flowline=--features flowline" \
  "kanal=--no-default-features --features channel-kanal"

echo
echo "== In use (against all three compiled in and not used)"
python3 scripts/bench_variants.py --rounds "$rounds" \
  "compiled=--features $all" \
  "errors-used=OVERHEAD_USE=errors;same:compiled" \
  "control-used=OVERHEAD_USE=control;same:compiled" \
  "data-used=OVERHEAD_USE=data;same:compiled" \
  "all-used=OVERHEAD_USE=errors,control,data;same:compiled"

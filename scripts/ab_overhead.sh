#!/usr/bin/env bash
# Compares Pipefitter's per-item overhead between a base revision and the working
# tree, with the two builds run alternately so drift in machine load hits both.
#
#   scripts/ab_overhead.sh [base-ref] [rounds] [-- cargo feature flags for the candidate]
#
# Defaults: base `master`, 7 rounds. Prints, per case, the median ns/item of
# each build and the difference. Uses `examples/overhead_bench.rs`; a base
# revision without that example gets it copied in.
set -euo pipefail

base=${1:-master}
rounds=${2:-7}
shift $(( $# >= 2 ? 2 : $# )) || true
[[ "${1:-}" == "--" ]] && shift
cand_features=("$@")

root=$(git rev-parse --show-toplevel)
work=${AB_WORK:-${TMPDIR:-/tmp}/pipefitter-ab}
mkdir -p "$work"
rm -rf "$work/base"
git -C "$root" worktree remove --force "$work/base" 2>/dev/null || true
git -C "$root" worktree add --detach "$work/base" "$base" >/dev/null
trap 'git -C "$root" worktree remove --force "$work/base" >/dev/null 2>&1 || true' EXIT
cp "$root/examples/overhead_bench.rs" "$work/base/examples/overhead_bench.rs"

echo "building base ($base) and candidate (working tree ${cand_features[*]:-default features})" >&2
(cd "$work/base" && CARGO_TARGET_DIR="$work/target-base" cargo build -q --release --example overhead_bench)
(cd "$root" && CARGO_TARGET_DIR="$work/target-cand" cargo build -q --release --example overhead_bench ${cand_features[@]+"${cand_features[@]}"})
base_bin="$work/target-base/release/examples/overhead_bench"
cand_bin="$work/target-cand/release/examples/overhead_bench"

: > "$work/base.txt"
: > "$work/cand.txt"
# Alternate which build runs first, so a bias from going first or second
# (warm caches, clock boost) falls on both equally.
for ((i = 0; i < rounds; i++)); do
  if (( i % 2 == 0 )); then
    "$base_bin" >> "$work/base.txt"
    "$cand_bin" >> "$work/cand.txt"
  else
    "$cand_bin" >> "$work/cand.txt"
    "$base_bin" >> "$work/base.txt"
  fi
done

python3 - "$work/base.txt" "$work/cand.txt" <<'PY'
import statistics, sys
def load(path):
    out = {}
    for line in open(path):
        case, value = line.split()
        out.setdefault(case, []).append(float(value))
    return out
base, cand = load(sys.argv[1]), load(sys.argv[2])
print(f"{'case':<8} {'base':>8} {'cand':>8} {'diff':>7}   (median ns/item; spread = max-min of the candidate)")
for case in base:
    b, c = statistics.median(base[case]), statistics.median(cand.get(case, [float('nan')]))
    spread = max(cand[case]) - min(cand[case]) if case in cand else float('nan')
    print(f"{case:<8} {b:>8.1f} {c:>8.1f} {100*(c-b)/b:>+6.1f}%   spread {spread:.1f}")
PY

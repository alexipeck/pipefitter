#!/usr/bin/env bash
# The measurement campaign: ground-truth sweeps, then the node's modes.
# Run on the GPU machine from tools/gpu-bench:  nohup ./campaign.sh > results/campaign.log 2>&1 &
# Each experiment writes results/<name>.log. Pass names to run a subset.
set -u
B=./target/release/pipefitter-gpu-bench
mkdir -p results

gpu_busy() {
  # Anything on the GPU besides the desktop compositor invalidates a run.
  nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -v kwin_wayland | grep -v pipefitter-gpu-bench
}

ex() {
  local name=$1; shift
  if [ ${#ONLY[@]} -gt 0 ] && [[ ! " ${ONLY[*]} " =~ " $name " ]]; then return; fi
  if other=$(gpu_busy) && [ -n "$other" ]; then
    echo "$(date +%T) SKIP $name: GPU in use by: $other"
    return
  fi
  echo "$(date +%T) START $name: $*"
  { echo "# $name: $*"; nvidia-smi --query-gpu=name,driver_version,temperature.gpu --format=csv,noheader; "$@"; } > "results/$name.log" 2>&1
  echo "$(date +%T) END $name: $(tail -1 results/$name.log | cut -c1-200)"
}

ONLY=("$@")

# 1. Ground truth: Fixed at every ladder step, then Tune from capacity.
ex sweep-cliff    $B sweep job=cliff   secs=15 tune_secs=180
ex sweep-compute  $B sweep job=compute secs=15 tune_secs=180
ex sweep-tiny     $B sweep job=tiny    secs=15 tune_secs=120
ex sweep-stream   $B sweep job=stream  secs=15 tune_secs=180
ex sweep-march    $B sweep job=march   secs=15 tune_secs=180

# 2. Modes, on the job with a real optimum below capacity.
ex cliff-trickle    $B run job=cliff sizing=tune supply=rate:60000@90 report=10
ex cliff-consumer   $B run job=cliff sizing=tune supply=sat@120 consumer=150000 report=10
ex cliff-phases     $B run job=cliff sizing=tune supply=sat@90+rate:100000@60+sat@90 report=10
ex cliff-interfere  $B run job=cliff sizing=tune supply=sat@240 interfere=100:60 report=10
ex cliff-two-dev    $B run job=cliff sizing=tune supply=sat@180 devices=2 report=10
ex cliff-retire     $B run job=cliff sizing=tune supply=sat@120 devices=2 fail_at=300 report=10
ex cliff-spread     $B run job=cliff sizing=spread supply=bursts:2400:20@150 capacity=4096 report=10

# 3. Spreading where the work is copies and where it is branchy compute.
ex stream-spread    $B run job=stream sizing=spread supply=bursts:600:12@120 report=10
ex march-spread     $B run job=march sizing=spread supply=bursts:3000:4@120 report=10

# 4. Flat out through Pipefitter: as much of the GPU as one node can hold.
ex burn-pipefitter       $B run job=burn sizing=fixed supply=sat@60 slots=4 lease=256 check_every=1 report=10
ex burn-tune        $B run job=burn sizing=tune supply=sat@120 slots=4 lease=256 check_every=1 report=10

echo "$(date +%T) campaign done"

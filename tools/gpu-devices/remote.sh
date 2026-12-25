#!/usr/bin/env bash
# Copies this checkout to another machine over ssh, builds one backend crate
# there and runs it. Nothing is ever deleted on the other machine.
#
#   remote.sh <ssh-host> <remote-dir> <crate> [arguments for the backend...]
#   remote.sh gpu-box work/pipefitter-gpu-trials vulkan raw secs=5
#
# The checkout goes to <remote-dir>/pipefitter and the build to <remote-dir>/target
# (set REMOTE_TARGET to put the build elsewhere). SYNC=0 skips the copy.
set -eu
host=$1
dir=$2
crate=$3
shift 3
root=$(cd "$(dirname "$0")/../.." && pwd)
if [ "${SYNC:-1}" = 1 ]; then
    # What git tracks or would track: ignored files stay on this machine.
    ssh "$host" "mkdir -p $dir/pipefitter"
    (cd "$root" && git ls-files -z --cached --others --exclude-standard) | while IFS= read -r -d '' file; do
        [ -e "$root/$file" ] && printf '%s\0' "$file"
    done | rsync -a --from0 --files-from=- "$root/" "$host:$dir/pipefitter/"
fi
target=${REMOTE_TARGET:-$dir/target}
# `exec env` so that a relative <remote-dir> is taken from the home directory.
ssh "$host" "cd $dir/pipefitter/tools/gpu-devices/$crate && target=\$(cd ~ && mkdir -p $target && cd $target && pwd) && \
    PATH=\$HOME/.cargo/bin:\$PATH CARGO_TARGET_DIR=\$target cargo build --release --quiet ${CARGO_ARGS:-} && \
    PATH=\$HOME/.cargo/bin:\$PATH CARGO_TARGET_DIR=\$target cargo run --release --quiet ${CARGO_ARGS:-} -- $*"

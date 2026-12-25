#!/usr/bin/env python3
"""Runs `overhead_bench` built several ways, interleaved, and compares them.

    scripts/bench_variants.py [--rounds N] [--cases a,b] VARIANT...

A VARIANT is `name=cargo args`, optionally with environment settings before
the args, separated by `;`, and optionally `name@ref=...` to build a git
revision (in a worktree, with the working tree's `overhead_bench.rs` copied
in so the cases match) instead of the working tree:

    base=                                   default features
    errors=--features error-policy
    cgu1=CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1;
    all=--features error-policy,control,epoch-data
    old@master=                               branch `master`, default features
    used=OVERHEAD_USE=errors;same:all       the binary of `all`, run with
                                            OVERHEAD_USE=errors

Environment settings apply to the build and to every run of the variant.

Each variant gets its own target directory (under $BENCH_WORK, default
$TMPDIR/pipefitter-bench), so builds never overwrite each other. The first
variant is the baseline. It is also run twice per round as `A/A`, a second
copy of the same binary: the spread between the baseline and its copy is the
noise floor, and a difference smaller than it is not a difference.

Every round runs every binary once, in an order rotated each round, so a
bias from going first or last (clock boost, warm caches) falls on all of them.

Output: one row per case, the baseline's median ns/item, and per variant the
median change against the baseline and, in brackets, the range of per-round
changes (each round's variant run against that round's baseline run).
"""
import argparse
import os
import shlex
import shutil
import statistics
import subprocess
import sys

ROOT = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
WORK = os.environ.get("BENCH_WORK", os.path.join(os.environ.get("TMPDIR", "/tmp"), "pipefitter-bench"))


def parse_variant(spec):
    name, _, rest = spec.partition("=")
    name, _, ref = name.partition("@")
    env = {}
    if ";" in rest:
        env_part, _, rest = rest.partition(";")
        for item in env_part.split():
            key, _, value = item.partition("=")
            env[key] = value
    return name, ref, env, shlex.split(rest)


def source_tree(name, ref):
    if not ref:
        return ROOT
    tree = os.path.join(WORK, f"tree-{name}")
    subprocess.call(["git", "worktree", "remove", "--force", tree], cwd=ROOT, stderr=subprocess.DEVNULL)
    shutil.rmtree(tree, ignore_errors=True)
    subprocess.check_call(["git", "worktree", "add", "--detach", tree, ref], cwd=ROOT, stdout=subprocess.DEVNULL)
    shutil.copy2(os.path.join(ROOT, "examples", "overhead_bench.rs"), os.path.join(tree, "examples", "overhead_bench.rs"))
    return tree


def build(name, ref, env, args):
    target = os.path.join(WORK, f"target-{name}")
    full_env = dict(os.environ, CARGO_TARGET_DIR=target, **env)
    cmd = ["cargo", "build", "-q", "--release", "--example", "overhead_bench", *args]
    print(f"building {name}{'@' + ref if ref else ''}: {' '.join(f'{k}={v}' for k, v in env.items())} {' '.join(cmd)}", file=sys.stderr)
    tree = source_tree(name, ref)
    subprocess.check_call(cmd, cwd=tree, env=full_env)
    if ref:
        subprocess.call(["git", "worktree", "remove", "--force", tree], cwd=ROOT)
    binary = os.path.join(WORK, f"bin-{name}")
    shutil.copy2(os.path.join(target, "release", "examples", "overhead_bench"), binary)
    return binary


def run(binary, cases, variant_env):
    env = dict(os.environ, **variant_env)
    if cases:
        env["OVERHEAD_CASES"] = cases
    out = subprocess.check_output([binary], env=env, text=True)
    result = {}
    for line in out.splitlines():
        case, value = line.split()
        result[case] = float(value)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--cases", default="")
    parser.add_argument("--no-build", action="store_true", help="reuse the binaries already built")
    parser.add_argument("variants", nargs="+")
    opts = parser.parse_args()
    os.makedirs(WORK, exist_ok=True)

    variants = [parse_variant(v) for v in opts.variants]
    binaries = {}
    envs = {}
    for name, ref, env, args in variants:
        envs[name] = env
        if len(args) == 1 and args[0].startswith("same:"):
            binaries[name] = binaries[args[0][len("same:"):]]
        elif opts.no_build:
            binaries[name] = os.path.join(WORK, f"bin-{name}")
        else:
            binaries[name] = build(name, ref, env, args)
    base = variants[0][0]
    order = [base, "A/A"] + [name for name, _, _, _ in variants[1:]]
    binaries["A/A"] = binaries[base]
    envs["A/A"] = envs[base]

    runs = {name: [] for name in order}
    for r in range(opts.rounds):
        shift = r % len(order)
        for name in order[shift:] + order[:shift]:
            runs[name].append(run(binaries[name], opts.cases, envs[name]))
        print(f"round {r + 1}/{opts.rounds}", file=sys.stderr)

    cases = list(runs[base][0].keys())
    header = f"{'case':<8} {base + ' ns':>10}"
    for name in order[1:]:
        header += f" {name:>22}"
    print(header)
    for case in cases:
        b = [run[case] for run in runs[base]]
        row = f"{case:<8} {statistics.median(b):>10.1f}"
        for name in order[1:]:
            v = [run[case] for run in runs[name]]
            med = 100 * (statistics.median(v) - statistics.median(b)) / statistics.median(b)
            per_round = sorted(100 * (x - y) / y for x, y in zip(v, b))
            lo, hi = per_round[len(per_round) // 4], per_round[(3 * len(per_round)) // 4]
            row += f" {med:>+7.1f}% [{lo:>+5.1f},{hi:>+5.1f}]"
        print(row)
    print("change = median of the variant against the baseline's median; brackets = interquartile range of per-round changes")


if __name__ == "__main__":
    main()

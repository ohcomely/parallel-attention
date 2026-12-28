#!/usr/bin/env python3
"""Run an experiment described by a TOML spec.

Specs live in one folder per platform; results go to results/<platform>/<spec>/ unless --out is given:

    experiments/mac/      sanity.toml, timing.toml         CPU path on the MacBook (mpirun)
    experiments/merlin/   check.toml, scaling.toml         CPU experiments on Merlin7 (build.sh, job.sbatch)
    experiments/daint/    check.toml, e1_strong.toml ...   GPU experiments on Daint, the paper's numbers
                                                           (build.sh, test.sbatch, job.sbatch)

    python3 experiments/run.py experiments/mac/sanity.toml              # run locally
    python3 experiments/run.py experiments/daint/e1_strong.toml --dry-run   # runs, grids and commands only
    python3 experiments/run.py experiments/merlin/scaling.toml --job 2  # only job 2 (one Slurm allocation per job)
    python3 experiments/run.py experiments/daint/e1_pilot.toml --P 1 4 8  # only these rank counts

A spec has top-level settings, a [defaults] table and one or more [[run]] tables:

    jobs     = 2                           # independent repetitions of the whole experiment (allocations)
    shuffle  = true                        # randomise the order of P values and of runs within each P
    launcher = ["mpirun", "-np", "{P}"]    # command prefix; {P} = rank count, {nodes} = ceil(P / ranks_per_node)
    ranks_per_node = 16                     # only needed when the launcher uses {nodes}
    env      = { VECLIB_MAXIMUM_THREADS = "1" }

    [defaults]                              # applies to every run
    n = 16384
    d = 4096

    [[run]]                                 # list values expand as a Cartesian product
    alg = ["ring", "2d"]
    P   = [8, 16, 32]

`T = "tstar"` runs T*/2, T* and 2 T* from tstar.toml next to the spec (tools/tstar.py, from a calibration run).
Every key other than P becomes an attnbench option (`max_reps = 60` -> `--max-reps 60`, `check = true` -> `--check`).
`timeline = true` writes timeline_<alg>_P<P>_T<T>[_<grid>]_job<j>.csv next to results.csv. All runs with the same P in one job
go into a single `attnbench --batch` call. Each job's rows are labelled <platform>/<spec>-<job> in the job_id column.
"""
import argparse
import itertools
import math
import os
import random
import shlex
import subprocess
import sys

try:
    import tomllib  # Python >= 3.11
except ModuleNotFoundError:
    import tomli as tomllib  # pip install tomli
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOP_LEVEL = {"jobs", "shuffle", "launcher", "ranks_per_node", "env", "defaults", "run"}


def expand(spec):
    """All run configurations (dicts) of the spec, in spec order."""
    defaults = spec.get("defaults", {})
    runs = []
    for block in spec.get("run", []):
        merged = {**defaults, **block}
        require("P" in merged, f"run {block} has no P")
        keys = list(merged)
        values = [v if isinstance(v, list) else [v] for v in merged.values()]
        runs += [dict(zip(keys, combo)) for combo in itertools.product(*values)]
    return runs


def resolve_tstar(runs, spec, spec_path):
    """Replace T = "tstar" by T*/2, T*, 2 T* from the table next to the spec (tstar.toml, written by tools/tstar.py),
    keeping the values that divide the blocks exactly."""
    if not any(r.get("T") == "tstar" for r in runs):
        return runs
    table_path = spec_path.parent / "tstar.toml"
    require(table_path.exists(), f"T = \"tstar\" needs {table_path} (tools/tstar.py on a calibration run)")
    table = tomllib.loads(table_path.read_text())
    sys.path.insert(0, str(ROOT / "tools"))
    import costmodel as cm
    out = []
    for r in runs:
        if r.get("T") != "tstar":
            out.append(r)
            continue
        section = table.get(f"rpn{spec.get('ranks_per_node')}", {}).get(f"n{r['n']}", {})
        name = f"{r['alg']}.P{r['P']}"
        require(name in section, f"{table_path}: no T* for {name} at n = {r['n']}, ranks_per_node = "
                                 f"{spec.get('ranks_per_node')}")
        t = section[name]
        grid = r.get("grid", "auto")
        for T in (t // 2, t, 2 * t):
            if T < 1 or r["n"] % T:
                continue
            if grid != "auto" and not cm.valid(r["n"], r["d"], r.get("d2", r["d"]),
                                               tuple(int(x) for x in grid.split("x")), r["n"] // T):
                continue
            out.append({**r, "T": T})
    return out


def require(ok, msg):
    if not ok:
        sys.exit(f"error: {msg}")


def options(run, out_dir, job):
    """attnbench options for one run (without P, --out and --batch)."""
    args = []
    for key, value in run.items():
        if key == "P":
            continue
        flag = "--" + key.replace("_", "-")
        if key == "timeline" and value is True:
            grid = f"_{run['grid']}" if run.get("grid", "auto") != "auto" else ""
            value = out_dir / f"timeline_{run['alg']}_P{run['P']}_T{run.get('T', 1)}{grid}_job{job}.csv"
        if value is True:
            args.append(flag)
        elif value is not False:
            args += [flag, str(value)]
    return args


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", type=Path)
    ap.add_argument("--out", type=Path, help="output directory (default: results/<platform>/<spec>)")
    ap.add_argument("--bench", type=Path, default=ROOT / "build" / "attnbench")
    ap.add_argument("--seed", type=int, default=0, help="seed for the run order")
    ap.add_argument("--job", type=int, help="run only this job (1 .. jobs), e.g. one per Slurm allocation")
    ap.add_argument("--P", type=int, nargs="+", metavar="P",
                    help="run only these rank counts, e.g. small P on a debug allocation and large P elsewhere")
    ap.add_argument("--dry-run", action="store_true", help="print plans and commands, run nothing")
    a = ap.parse_args()

    spec = tomllib.loads(a.spec.read_text())
    unknown = set(spec) - TOP_LEVEL
    require(not unknown, f"unknown top-level keys {sorted(unknown)} in {a.spec}")
    platform, name = a.spec.resolve().parent.name, a.spec.stem
    jobs = spec.get("jobs", 1)
    launcher = spec.get("launcher", ["mpirun", "-np", "{P}"])
    rpn = spec.get("ranks_per_node")
    require(rpn or not any("{nodes}" in part for part in launcher), "launcher uses {nodes}: set ranks_per_node")
    out_dir = (a.out or ROOT / "results" / platform / name).resolve()
    require(a.job is None or 1 <= a.job <= jobs, f"--job must be in 1 .. {jobs}")
    runs = resolve_tstar(expand(spec), spec, a.spec.resolve())
    if a.P:
        runs = [r for r in runs if r["P"] in a.P]
    require(runs, f"{a.spec} defines no runs" + (f" with P in {a.P}" if a.P else ""))
    require(a.bench.exists() or a.dry_run, f"{a.bench} not found; build first (cmake --build build)")

    if a.dry_run and a.bench.exists():  # show what the cost model picks for each run
        for run in runs:
            plan = subprocess.run([a.bench, "--plan", "--P", str(run["P"]), *options(run, out_dir, 1)],
                                  capture_output=True, text=True)
            print(("  " if plan.returncode == 0 else "! ") + (plan.stdout or plan.stderr).strip())

    batch_dir = out_dir / "batches"
    if not a.dry_run:
        batch_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **{k: str(v) for k, v in spec.get("env", {}).items()}}
    rng = random.Random(a.seed)
    failed = []
    for job in range(1, jobs + 1):
        by_P = defaultdict(list)
        for run in runs:
            by_P[run["P"]].append(run)
        order = list(by_P)
        if spec.get("shuffle", False):
            rng.shuffle(order)
            for P in order:
                rng.shuffle(by_P[P])
        if a.job is not None and job != a.job:  # skipped after shuffling, so the order matches a full run
            continue
        job_id = f"{platform}/{name}-{job}"
        for P in order:
            batch = batch_dir / f"job{job}_P{P}.txt"
            lines = [shlex.join(options(run, out_dir, job)) for run in by_P[P]]
            nodes = str(math.ceil(P / rpn)) if rpn else ""
            cmd = [part.replace("{P}", str(P)).replace("{nodes}", nodes) for part in launcher]
            cmd += [str(a.bench), "--batch", str(batch), "--out", str(out_dir / "results.csv")]
            print(f"[{job_id}] P={P}: {len(lines)} run(s)\n  $ {shlex.join(cmd)}")
            if a.dry_run:
                print("".join(f"    {line}\n" for line in lines), end="")
                continue
            batch.write_text("".join(line + "\n" for line in lines))
            if subprocess.run(cmd, env={**env, "ATTN_JOB_ID": job_id}, stdin=subprocess.DEVNULL).returncode:
                failed.append(f"{job_id} P={P}")

    if not a.dry_run:
        print(f"results: {out_dir / 'results.csv'}")
        print(f"summary: python3 {ROOT / 'tools' / 'stats.py'} {out_dir / 'results.csv'}")
    require(not failed, f"failed batches: {', '.join(failed)}")


if __name__ == "__main__":
    main()

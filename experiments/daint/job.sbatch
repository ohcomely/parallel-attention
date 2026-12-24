#!/bin/bash
# One allocation of a Daint GPU experiment (GH200 nodes, 4 GPUs each, one rank per GPU).
# Pass the account and the size on the command line; P = 4 x nodes at most. Options after SPEC go to run.py:
#     sbatch -A ACCOUNT -p debug -N 2 experiments/daint/job.sbatch experiments/daint/check.toml
#     sbatch -A ACCOUNT -p debug -N 8 experiments/daint/job.sbatch experiments/daint/e1_pilot.toml --P 1 4 8 16 32
#     sbatch -A ACCOUNT -N 32 -t 02:00:00 --array=1-2%1 experiments/daint/job.sbatch experiments/daint/e1_strong.toml
# Submit from the repository root after experiments/daint/build.sh.
#SBATCH --partition=normal
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --uenv=prgenv-gnu/26.9:v2
#SBATCH --view=default
#SBATCH --job-name=attn
#SBATCH --output=attn-%j.out
set -euo pipefail
source experiments/daint/env.sh

spec=${1:?usage: sbatch -A ACCOUNT -N NODES experiments/daint/job.sbatch SPEC [run.py options]}
shift
job=${SLURM_ARRAY_TASK_ID:+--job $SLURM_ARRAY_TASK_ID}   # an array task runs one of the spec's jobs
python3 -u experiments/run.py "$spec" $job "$@"   # -u: unbuffered, so the .out file fills as runs finish

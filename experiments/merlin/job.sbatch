#!/bin/bash
# One allocation of a Merlin7 CPU experiment: 8 EPYC 7742 nodes x 16 ranks x 8 cores (P up to 128).
#     sbatch experiments/merlin/job.sbatch SPEC [JOB]            (JOB = which of the spec's `jobs`; default all)
#     sbatch --array=1-4%1 experiments/merlin/job.sbatch SPEC    (one allocation per job, one after another)
# Submit from the repository root after experiments/merlin/build.sh.
#SBATCH --cluster=merlin7
#SBATCH --partition=hourly
#SBATCH --time=01:00:00
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --job-name=attn
#SBATCH --output=attn-%j.out
set -euo pipefail

source experiments/merlin/env.sh
# Optional, recommended by the Merlin7 docs for inter-node Open MPI traffic (preview provider):
# export FI_PROVIDER=lnx FI_LNX_PROV_LINKS="shm+cxi:cxi0"

spec=${1:?usage: sbatch experiments/merlin/job.sbatch SPEC [JOB]}
job=${2:-${SLURM_ARRAY_TASK_ID:-}}
job=${job:+--job $job}
python3 -u experiments/run.py "$spec" $job   # -u: unbuffered, so the .out file fills as runs finish

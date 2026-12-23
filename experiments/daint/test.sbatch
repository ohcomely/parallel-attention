#!/bin/bash
# The unit tests on one Daint GH200 node (4 GPUs), after experiments/daint/build.sh:
#     sbatch -A ACCOUNT experiments/daint/test.sbatch
#SBATCH --partition=debug
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --uenv=prgenv-gnu/26.9:v2
#SBATCH --view=default
#SBATCH --job-name=attn-test
#SBATCH --output=attn-test-%j.out
set -euo pipefail
source experiments/daint/env.sh
nvidia-smi -L
ldd build/attnbench | grep -q libnccl || { echo "attnbench is not linked to NCCL"; exit 1; }
ctest --test-dir build --output-on-failure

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
export MPICH_GPU_SUPPORT_ENABLED=1
nvidia-smi -L
ldd build/attnbench | grep -q libmpi_gtl_cuda || { echo "attnbench is not linked to the GTL library"; exit 1; }
ctest --test-dir build --output-on-failure

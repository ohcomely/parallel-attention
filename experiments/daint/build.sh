#!/bin/bash
# Build the GPU path on a Daint login node, from the repository root:  experiments/daint/build.sh
# Uses the prgenv-gnu uenv (GCC, CUDA, cuBLAS, NCCL with the Slingshot plugin, Cray MPICH); the same image is named in
# job.sbatch and test.sbatch. Pulls the image on first use. Then, on one node of the debug partition:
#     sbatch -A ACCOUNT experiments/daint/test.sbatch
#     sbatch -A ACCOUNT -p debug -N 2 experiments/daint/job.sbatch experiments/daint/check.toml
set -euo pipefail
UENV=prgenv-gnu/26.9:v2

if ! uenv image inspect "$UENV" >/dev/null 2>&1; then
  uenv repo status >/dev/null 2>&1 || uenv repo create
  uenv image pull "$UENV"
fi

# ctest launches the MPI tests with srun, one rank per GPU, at most 4 ranks (one node, no GPU sharing).
uenv run --view=default "$UENV" -- bash -c '
  set -euo pipefail
  cmake -S . -B build -DATTN_GPU=ON -DCMAKE_CUDA_ARCHITECTURES=90 \
    -DMPIEXEC_EXECUTABLE="$(command -v srun)" -DMPIEXEC_NUMPROC_FLAG=-n \
    "-DATTN_MPIEXEC_EXTRA=--cpus-per-task=72;--gpus-per-task=1" "-DATTN_TEST_RANKS=1;2;4"
  cmake --build build -j 8'

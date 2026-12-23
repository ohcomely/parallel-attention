#!/bin/bash
# Build the CPU path on a Merlin7 login node, from the repository root:  experiments/merlin/build.sh
# Then: sbatch experiments/merlin/job.sbatch experiments/merlin/check.toml
set -euo pipefail
source experiments/merlin/env.sh
cmake -S . -B build
cmake --build build -j 8

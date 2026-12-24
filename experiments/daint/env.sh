# Daint run environment, sourced by test.sbatch and job.sbatch. The GPU build communicates through NCCL; MPI only
# moves host data, so GPU-aware MPI stays off (CSCS: GPU-aware MPI together with NCCL can deadlock).
export MPICH_GPU_SUPPORT_ENABLED=0
# CSCS recommendations for NCCL with a uenv (docs.cscs.ch, communication/nccl): the libfabric plugin for Slingshot,
# GPU Direct RDMA, no LL128 protocol, libfabric settings tuned for Alps, more channels for send / recv.
export NCCL_NET="AWS Libfabric"
export NCCL_NET_GDR_LEVEL=PHB
export NCCL_CROSS_NIC=1
export NCCL_PROTO=^LL128
export NCCL_NCHANNELS_PER_NET_PEER=4
export FI_CXI_DEFAULT_CQ_SIZE=131072
export FI_CXI_DEFAULT_TX_SIZE=16384
export FI_CXI_DISABLE_HOST_REGISTER=1
export FI_CXI_RX_MATCH_MODE=software
export FI_MR_CACHE_MONITOR=userfaultfd
# Rendezvous and registration-cache settings that the Daint container engine sets by default since 2026-06 (Daint
# changelog) but a uenv does not: without them NCCL all-gather across nodes reached 12.5-13 GB/s per GPU, with them
# 22.4-22.9 GB/s (MPI: 20.5). nccl-tests, 4 nodes, 512 MB, jobs 5707206 / 5707211 / 5707218.
export FI_CXI_RDZV_PROTO=alt_read
export FI_CXI_RDZV_EAGER_SIZE=0
export FI_CXI_RDZV_GET_MIN=0
export FI_CXI_RDZV_THRESHOLD=0
export FI_MR_CACHE_MAX_SIZE=-1
export FI_MR_CACHE_MAX_COUNT=524288
export FI_CXI_SAFE_DEVMEM_COPY_THRESHOLD=16777216
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}

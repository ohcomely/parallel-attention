// NCCL backend of Comm (GPU build with ATTN_NCCL). One ncclComm per Comm, created over the same ranks in the same
// order, and one non-blocking stream per Comm, so pending point-to-point operations on one communicator (Split's
// hand-off) never hold up compute on the default stream or collectives on another communicator. MPI only
// exchanges the NCCL id here; it never sees device memory (run with MPICH_GPU_SUPPORT_ENABLED=0).
#include <cuda_runtime.h>
#include <nccl.h>

#include <stdexcept>
#include <string>

#include "attn/comm.hpp"

namespace attn {

namespace {

void check(ncclResult_t r, const char* what) {
  if (r != ncclSuccess) throw std::runtime_error(std::string(what) + ": " + ncclGetErrorString(r));
}
void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define ATTN_CHECK(call) check((call), #call)

ncclDataType_t nccl(Dtype t) { return t == Dtype::f32 ? ncclFloat : ncclDouble; }

}  // namespace

std::string comm_library() {
  int v = 0;
  ATTN_CHECK(ncclGetVersion(&v));  // major * 10000 + minor * 100 + patch since NCCL 2.9
  return "NCCL " + std::to_string(v / 10000) + "." + std::to_string(v / 100 % 100) + "." + std::to_string(v % 100);
}

#define COMM static_cast<ncclComm_t>(nccl_)
#define STREAM static_cast<cudaStream_t>(stream_)

void Comm::backend_init() {
  ncclUniqueId id;
  if (rank_ == 0) ATTN_CHECK(ncclGetUniqueId(&id));
  MPI_Bcast(&id, sizeof id, MPI_BYTE, 0, comm_);
  ncclComm_t c;
  ATTN_CHECK(ncclCommInitRank(&c, size_, id, rank_));
  cudaStream_t s;
  ATTN_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  nccl_ = c;
  stream_ = s;
}

void Comm::backend_free() {  // no throwing from destructors: errors at teardown are ignored
  if (nccl_) ncclCommDestroy(COMM);
  if (stream_) cudaStreamDestroy(STREAM);
  nccl_ = stream_ = nullptr;
}

void Comm::do_allgather(const void* send, void* recv, int64_t count, Dtype t) {
  ATTN_CHECK(ncclAllGather(send, recv, size_t(count), nccl(t), COMM, STREAM));
  ATTN_CHECK(cudaStreamSynchronize(STREAM));
}

void Comm::do_reduce_scatter(const void* send, void* recv, int64_t count, Dtype t) {
  ATTN_CHECK(ncclReduceScatter(send, recv, size_t(count), nccl(t), ncclSum, COMM, STREAM));
  ATTN_CHECK(cudaStreamSynchronize(STREAM));
}

void Comm::do_allreduce(void* buf, int64_t count, Dtype t, Op op) {
  ATTN_CHECK(ncclAllReduce(buf, buf, size_t(count), nccl(t), op == Op::max ? ncclMax : ncclSum, COMM, STREAM));
  ATTN_CHECK(cudaStreamSynchronize(STREAM));
}

namespace {
void* record(cudaStream_t s) {
  cudaEvent_t e;
  ATTN_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  ATTN_CHECK(cudaEventRecord(e, s));
  return e;
}
}  // namespace

void Comm::do_isend(const void* buf, int64_t count, Dtype t, int dest, int, Request& r) {
  ATTN_CHECK(ncclSend(buf, size_t(count), nccl(t), dest, COMM, STREAM));
  r.event = record(STREAM);
}

void Comm::do_irecv(void* buf, int64_t count, Dtype t, int src, int, Request& r) {
  ATTN_CHECK(ncclRecv(buf, size_t(count), nccl(t), src, COMM, STREAM));
  r.event = record(STREAM);
}

void Comm::do_wait(Request& r) {
  if (!r.event) return;  // never started (default Request), or already waited for
  ATTN_CHECK(cudaEventSynchronize(static_cast<cudaEvent_t>(r.event)));
  ATTN_CHECK(cudaEventDestroy(static_cast<cudaEvent_t>(r.event)));
  r.event = nullptr;
}

void Comm::do_sendrecv(const void* send, int64_t send_count, int dest, void* recv, int64_t recv_count, int src,
                       Dtype t) {
  ATTN_CHECK(ncclGroupStart());
  ATTN_CHECK(ncclSend(send, size_t(send_count), nccl(t), dest, COMM, STREAM));
  ATTN_CHECK(ncclRecv(recv, size_t(recv_count), nccl(t), src, COMM, STREAM));
  ATTN_CHECK(ncclGroupEnd());
  ATTN_CHECK(cudaStreamSynchronize(STREAM));
}

}  // namespace attn

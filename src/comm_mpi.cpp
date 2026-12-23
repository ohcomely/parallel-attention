// MPI backend of Comm: the CPU path, and the GPU path without NCCL (needs a GPU-aware MPI).
#include "attn/comm.hpp"

namespace attn {

namespace {
MPI_Datatype mpi(Dtype t) { return t == Dtype::f32 ? MPI_FLOAT : MPI_DOUBLE; }
}  // namespace

std::string comm_library() { return ""; }

void Comm::backend_init() {}
void Comm::backend_free() {}

void Comm::do_allgather(const void* send, void* recv, int64_t count, Dtype t) {
  MPI_Allgather(send, to_int(count), mpi(t), recv, to_int(count), mpi(t), comm_);
}

void Comm::do_reduce_scatter(const void* send, void* recv, int64_t count, Dtype t) {
  MPI_Reduce_scatter_block(send, recv, to_int(count), mpi(t), MPI_SUM, comm_);
}

void Comm::do_allreduce(void* buf, int64_t count, Dtype t, Op op) {
  MPI_Allreduce(MPI_IN_PLACE, buf, to_int(count), mpi(t), op == Op::max ? MPI_MAX : MPI_SUM, comm_);
}

void Comm::do_isend(const void* buf, int64_t count, Dtype t, int dest, int tag, Request& r) {
  MPI_Isend(buf, to_int(count), mpi(t), dest, tag, comm_, &r.handle);
}

void Comm::do_irecv(void* buf, int64_t count, Dtype t, int src, int tag, Request& r) {
  MPI_Irecv(buf, to_int(count), mpi(t), src, tag, comm_, &r.handle);
}

void Comm::do_wait(Request& r) { MPI_Wait(&r.handle, MPI_STATUS_IGNORE); }

void Comm::do_sendrecv(const void* send, int64_t send_count, int dest, void* recv, int64_t recv_count, int src,
                       Dtype t) {
  MPI_Sendrecv(send, to_int(send_count), mpi(t), dest, 0, recv, to_int(recv_count), mpi(t), src, 0, comm_,
               MPI_STATUS_IGNORE);
}

}  // namespace attn

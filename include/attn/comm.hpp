#pragma once
#include <mpi.h>

#include <cstdint>
#include <string>
#include <vector>

#include "attn/common.hpp"
#include "attn/timers.hpp"

namespace attn {

enum class Op { max, sum };
enum class Dtype { f32, f64 };

template <class T>
constexpr Dtype dtype_of();
template <>
constexpr Dtype dtype_of<float>() { return Dtype::f32; }
template <>
constexpr Dtype dtype_of<double>() { return Dtype::f64; }

struct Request {
  MPI_Request handle = MPI_REQUEST_NULL;  // MPI backend
  void* event = nullptr;                  // NCCL backend: CUDA event recorded after the operation
  Phase phase = Phase::S_handoff;
  bool idle = false;  // time in wait() counts as idle_handoff instead of comm
};

// "NCCL x.y.z" when the algorithms communicate through NCCL (GPU build with ATTN_NCCL), "" when through MPI.
std::string comm_library();

// The only place that communicates inside algorithms. Owns its MPI_Comm (and, with NCCL, an ncclComm and a stream
// over the same ranks, in the same rank order). Buffers are device memory (attn/device.hpp).
//
// Backends (one is compiled in): comm_mpi.cpp issues MPI calls; comm_nccl.cpp issues NCCL calls on the
// communicator's own non-blocking stream and waits for them, so every call here is complete when it returns,
// except isend / irecv, which complete in wait(). Either way the device's compute work is synchronised first.
class Comm {
 public:
  Comm() = default;
  Comm(MPI_Comm owned, Timers& t);  // collective over `owned`
  Comm(Comm&& o) noexcept { *this = std::move(o); }
  Comm& operator=(Comm&& o) noexcept;
  Comm(const Comm&) = delete;
  Comm& operator=(const Comm&) = delete;
  ~Comm();
  static Comm dup(MPI_Comm comm, Timers& t);

  int size() const { return size_; }
  int rank() const { return rank_; }
  std::vector<int> ranks_in(const Comm& other) const;  // rank in `other` of each rank of this communicator

  template <class T>
  void allgather(const T* send, T* recv, int64_t count, Phase ph) {
    const double t0 = start();
    do_allgather(send, recv, count, dtype_of<T>());
    finish(ph, t0, double(size_ - 1) * count);
  }

  template <class T>
  void reduce_scatter(const T* send, T* recv, int64_t count, Phase ph) {
    const double t0 = start();
    do_reduce_scatter(send, recv, count, dtype_of<T>());
    finish(ph, t0, double(size_ - 1) * count);
  }

  template <class T>
  void allreduce(T* buf, int64_t count, Op op, Phase ph) {
    const double t0 = start();
    do_allreduce(buf, count, dtype_of<T>(), op);
    finish(ph, t0, 2.0 * (size_ - 1) / size_ * count);
  }

  template <class T>
  Request isend(const T* buf, int64_t count, int dest, int tag, Phase ph) {
    const double t0 = start();
    Request r{.phase = ph, .idle = false};
    do_isend(buf, count, dtype_of<T>(), dest, tag, r);
    finish(ph, t0, 0);
    return r;
  }

  template <class T>
  Request irecv(T* buf, int64_t count, int src, int tag, Phase ph, bool idle_on_wait) {
    const double t0 = start();
    Request r{.phase = ph, .idle = idle_on_wait};
    do_irecv(buf, count, dtype_of<T>(), src, tag, r);
    finish(ph, t0, double(count));
    return r;
  }

  void wait(Request& r);

  template <class T>
  void sendrecv(const T* send, int64_t send_count, int dest, T* recv, int64_t recv_count, int src, Phase ph) {
    const double t0 = start();
    do_sendrecv(send, send_count, dest, recv, recv_count, src, dtype_of<T>());
    finish(ph, t0, double(recv_count));
  }

 private:
  // Device buffers must be complete before they are communicated (no-op after a Timed scope, which already
  // synchronised).
  static double start() {
    device_sync();
    return now();
  }
  void finish(Phase ph, double t0, double words, bool idle = false);

  // Backend (comm_mpi.cpp or comm_nccl.cpp). Tags only order point-to-point messages for MPI; NCCL matches
  // send / receive pairs in issue order on each communicator, which the algorithms respect.
  void backend_init();
  void backend_free();
  void do_allgather(const void* send, void* recv, int64_t count, Dtype t);
  void do_reduce_scatter(const void* send, void* recv, int64_t count, Dtype t);
  void do_allreduce(void* buf, int64_t count, Dtype t, Op op);
  void do_isend(const void* buf, int64_t count, Dtype t, int dest, int tag, Request& r);
  void do_irecv(void* buf, int64_t count, Dtype t, int src, int tag, Request& r);
  void do_wait(Request& r);
  void do_sendrecv(const void* send, int64_t send_count, int dest, void* recv, int64_t recv_count, int src, Dtype t);

  MPI_Comm comm_ = MPI_COMM_NULL;
  void* nccl_ = nullptr;    // ncclComm_t (NCCL backend)
  void* stream_ = nullptr;  // cudaStream_t (NCCL backend)
  Timers* timers_ = nullptr;
  int size_ = 0, rank_ = 0;
};

}  // namespace attn

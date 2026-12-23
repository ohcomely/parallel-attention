#include "attn/comm.hpp"

#include <utility>

namespace attn {

Comm::Comm(MPI_Comm owned, Timers& t) : comm_(owned), timers_(&t) {
  MPI_Comm_size(comm_, &size_);
  MPI_Comm_rank(comm_, &rank_);
  backend_init();
}

Comm& Comm::operator=(Comm&& o) noexcept {
  if (this != &o) {
    if (comm_ != MPI_COMM_NULL) {
      backend_free();
      MPI_Comm_free(&comm_);
    }
    comm_ = std::exchange(o.comm_, MPI_COMM_NULL);
    nccl_ = std::exchange(o.nccl_, nullptr);
    stream_ = std::exchange(o.stream_, nullptr);
    timers_ = o.timers_;
    size_ = o.size_;
    rank_ = o.rank_;
  }
  return *this;
}

Comm::~Comm() {
  if (comm_ != MPI_COMM_NULL) {
    backend_free();
    MPI_Comm_free(&comm_);
  }
}

Comm Comm::dup(MPI_Comm comm, Timers& t) {
  MPI_Comm out;
  MPI_Comm_dup(comm, &out);
  return Comm(out, t);
}

std::vector<int> Comm::ranks_in(const Comm& other) const {
  MPI_Group mine, theirs;
  MPI_Comm_group(comm_, &mine);
  MPI_Comm_group(other.comm_, &theirs);
  std::vector<int> from(static_cast<size_t>(size_)), to(static_cast<size_t>(size_));
  for (int r = 0; r < size_; ++r) from[size_t(r)] = r;
  MPI_Group_translate_ranks(mine, size_, from.data(), theirs, to.data());
  MPI_Group_free(&mine);
  MPI_Group_free(&theirs);
  return to;
}

void Comm::wait(Request& r) {
  const double t0 = start();
  do_wait(r);
  finish(r.phase, t0, 0, r.idle);
}

void Comm::finish(Phase ph, double t0, double words, bool idle) {
  timers_->add_comm(ph, idle, t0, now());
  timers_->words[int(ph)] += words;
}

}  // namespace attn

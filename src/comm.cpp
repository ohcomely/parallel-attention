#include "attn/comm.hpp"

#include <cstdlib>
#include <string>
#include <utility>

namespace attn {

namespace {

// A key for this rank's node, equal on the members of `comm` that share it.
int node_key(MPI_Comm comm) {
  int world;
  MPI_Comm_rank(MPI_COMM_WORLD, &world);
  if (const char* v = std::getenv("ATTN_RANKS_PER_NODE"); v && *v) return world / std::stoi(v);
  MPI_Comm local;
  MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local);
  int key;
  MPI_Allreduce(&world, &key, 1, MPI_INT, MPI_MIN, local);  // lowest world rank on the node
  MPI_Comm_free(&local);
  return key;
}

}  // namespace

Comm::Comm(MPI_Comm owned, Timers& t) : comm_(owned), timers_(&t) {
  MPI_Comm_size(comm_, &size_);
  MPI_Comm_rank(comm_, &rank_);
  const int key = node_key(comm_);
  node_.resize(size_t(size_));
  MPI_Allgather(&key, 1, MPI_INT, node_.data(), 1, MPI_INT, comm_);
  for (int k : node_) spans_ = spans_ || k != key;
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
    node_ = std::move(o.node_);
    spans_ = o.spans_;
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
  finish(r.phase, t0, 0, false, r.idle);
}

void Comm::finish(Phase ph, double t0, double words, bool inter, bool idle) {
  timers_->add_comm(ph, idle, t0, now());
  timers_->words[int(ph)] += words;
  if (inter) timers_->words_inter[int(ph)] += words;
}

}  // namespace attn

// Split 3D (T = 1) and Pipelined Split 3D (T > 1): producers compute exp(S - rowmax) for S = Q K^T on their shard,
// consumers gather it and compute the row sums and exp(S) V.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "algs.hpp"
#include "attn/costmodel.hpp"
#include "attn/kernels.hpp"
#include "attn/layout.hpp"
#include "softmax_v.hpp"

namespace attn {

namespace {

// Producer/consumer pairs are adjacent ranks (2r, 2r+1) so a pair shares a node; within each group the
// group rank r is mapped to (i,j,k) with the same rule as every other algorithm.
Role split_role(int rank) { return rank % 2 == 0 ? Role::producer : Role::consumer; }
int split_partner(int rank) { return rank ^ 1; }

Grid make_group_grid(MPI_Comm comm, Role role, Dims d, std::string_view map, Timers& t) {
  int rank;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm group;
  MPI_Comm_split(comm, int(role), rank, &group);
  Grid g = make_grid(group, d, map, t);
  MPI_Comm_free(&group);
  return g;
}

// Rows of one i: the a = n/(T p1) query rows of each block, in block order (n/p1 in all). Rank j of the fibre cj
// owns the j-th contiguous stretch of them, so Q is gathered and O reduce-scattered over cj once for all blocks,
// already in block order. Every stretch is one rectangle per block it touches.
struct RowSet {
  int64_t block_rows, a, start;  // global row of row x: (x / a) * block_rows + start + x % a
  std::vector<Block> pieces(int64_t lo, int64_t hi, int64_t col0, int64_t cols) const {
    std::vector<Block> out;
    for (int64_t x = lo; x < hi;) {
      const int64_t b = x / a, end = std::min(hi, (b + 1) * a);
      out.push_back({b * block_rows + start + x % a, end - x, col0, cols});
      x = end;
    }
    return out;
  }
};

// Per block, only S moves: the producer's reduce-scatter, row max and hand-off, the consumer's all-gather. Q is
// gathered before the first block; the row sums and O are reduced after the last one.
class AttnSplit final : public Attention {
 public:
  AttnSplit(const Plan& p, MPI_Comm comm)
      : Attention(p),
        T_(p.T),
        block_rows_(p.shape.n / p.T),
        L_(make_layout3d(p.shape, p.grid, block_rows_)),
        pair_(Comm::dup(comm, timers_)),
        role_(split_role(pair_.rank())),
        partner_(split_partner(pair_.rank())),
        g_(make_group_grid(comm, role_, p.grid, p.map, timers_)) {
    const auto [i, j, k] = g_.at;
    rows_ = T_ * L_.a;                 // n / p1
    owned_ = rows_ / g_.cj.size();     // n / (p1 p2)
    const RowSet set{block_rows_, L_.a, i * L_.a};
    for (auto& s : shard_) s = DeviceMat<float>(L_.s_rows, L_.b);
    if (role_ == Role::producer) {
      k_blk_ = {j * L_.b + i * L_.b_chunk, L_.b_chunk, k * L_.c1, L_.c1};
      k_own_ = DeviceMat<float>(k_blk_.rows, k_blk_.cols);
      k_ = DeviceMat<float>(L_.b, L_.c1);
      q_own_ = DeviceMat<float>(owned_, L_.c1);
      q_pieces_ = set.pieces(j * owned_, (j + 1) * owned_, k * L_.c1, L_.c1);
      q_ = DeviceMat<float>(rows_, L_.c1);
      s_ = DeviceMat<float>(L_.a, L_.b);
      max_ = DeviceMat<float>(L_.s_rows, 1);
    } else {
      v_blk_ = {j * L_.b + i * L_.b_chunk, L_.b_chunk, k * L_.c2, L_.c2};
      v_own_ = DeviceMat<float>(v_blk_.rows, v_blk_.cols);
      v_ = DeviceMat<float>(L_.b, L_.c2);
      s_ = DeviceMat<float>(L_.a, L_.b);
      o_partial_ = DeviceMat<float>(rows_, L_.c2);
      o_own_ = DeviceMat<float>(owned_, L_.c2);
      out_ = set.pieces(j * owned_, (j + 1) * owned_, k * L_.c2, L_.c2);
      sum_ = DeviceMat<float>(rows_, 1);
    }
  }

  Role role() const override { return role_; }

  std::vector<InputSlot> inputs() override {
    if (role_ == Role::consumer) return {{Array::V, v_blk_, v_own_.ptr()}};
    std::vector<InputSlot> slots{{Array::K, k_blk_, k_own_.ptr()}};
    float* at = q_own_.ptr();
    for (const Block& b : q_pieces_) {
      slots.push_back({Array::Q, b, at});
      at += b.rows * b.cols;
    }
    return slots;
  }

  void run() override {
    role_ == Role::producer ? run_producer() : run_consumer();
    timers_.block = -1;
  }

  std::vector<OutputPiece> output() const override {
    std::vector<OutputPiece> pieces;
    const float* at = o_own_.ptr();
    for (const Block& b : out_) {
      pieces.push_back({b, at});
      at += b.rows * b.cols;
    }
    return pieces;
  }

 private:
  void run_producer() {
    g_.ci.allgather(k_own_.ptr(), k_.ptr(), k_own_.size(), Phase::K);
    g_.cj.allgather(q_own_.ptr(), q_.ptr(), q_own_.size(), Phase::Q);
    const int64_t shard = L_.s_rows * L_.b;
    for (int b = 0; b < T_; ++b) {
      timers_.block = b;
      {
        Timed _(timers_, "gemm_s");
        gemm_nt(L_.a, L_.b, L_.c1, 1.f / std::sqrt(float(plan().shape.d1)), q_.ptr() + b * L_.a * L_.c1, L_.c1,
                k_.ptr(), L_.c1, 0.f, s_.ptr(), L_.b);
      }
      pair_.wait(req_[b % 2]);  // shard buffer from block b-2 must be sent before reuse
      g_.ck.reduce_scatter(s_.ptr(), shard_[b % 2].ptr(), shard, Phase::S_rs);
      softmax_exp(g_.cj, shard_[b % 2].ptr(), L_.s_rows, L_.b, max_.ptr(), timers_);  // send exp(S - max)
      req_[b % 2] = pair_.isend(shard_[b % 2].ptr(), shard, partner_, b, Phase::S_handoff);
    }
    for (auto& r : req_) pair_.wait(r);
  }

  void run_consumer() {
    const int64_t shard = L_.s_rows * L_.b;
    req_[0] = pair_.irecv(shard_[0].ptr(), shard, partner_, 0, Phase::S_handoff, true);
    g_.ci.allgather(v_own_.ptr(), v_.ptr(), v_own_.size(), Phase::V);
    for (int b = 0; b < T_; ++b) {
      timers_.block = b;
      pair_.wait(req_[b % 2]);
      if (b + 1 < T_)
        req_[(b + 1) % 2] = pair_.irecv(shard_[(b + 1) % 2].ptr(), shard, partner_, b + 1, Phase::S_handoff, true);
      g_.ck.allgather(shard_[b % 2].ptr(), s_.ptr(), shard, Phase::S_ag);
      { Timed _(timers_, "rowsum"); row_sum(L_.a, L_.b, s_.ptr(), L_.b, sum_.ptr() + b * L_.a); }
      {
        Timed _(timers_, "gemm_o");
        gemm_nn(L_.a, L_.c2, L_.b, 1.f, s_.ptr(), L_.b, v_.ptr(), L_.c2, 0.f, o_partial_.ptr() + b * L_.a * L_.c2,
                L_.c2);
      }
    }
    timers_.block = -1;
    g_.cj.allreduce(sum_.ptr(), rows_, Op::sum, Phase::rowstat);
    g_.cj.reduce_scatter(o_partial_.ptr(), o_own_.ptr(), o_own_.size(), Phase::O);
    {
      Timed _(timers_, "normalize");
      divide_rows(owned_, L_.c2, o_own_.ptr(), L_.c2, sum_.ptr() + g_.cj.rank() * owned_);
    }
  }

  int T_;
  int64_t block_rows_;
  Layout3D L_;
  Comm pair_;
  Role role_;
  int partner_;
  Grid g_;
  int64_t rows_ = 0, owned_ = 0;
  std::array<DeviceMat<float>, 2> shard_;
  std::array<Request, 2> req_;
  Block k_blk_, v_blk_;
  std::vector<Block> q_pieces_, out_;
  DeviceMat<float> k_own_, k_, q_own_, q_, s_, v_own_, v_, o_partial_, o_own_;
  DeviceMat<float> max_, sum_;
};

}  // namespace

namespace algs {

const AlgorithmSpec split{
    .name = "split",
    .description = "Split 3D (T = 1) / Pipelined Split 3D (T > 1); grid is per group of P/2 ranks",
    .groups = 2,
    .pipelined = true,
    .allows = [](Dims) { return true; },
    .validate = [](const Shape& s, Dims g, int T) { make_layout3d(s, g, exact_div(s.n, T, "n / T")); },
    .words =
        [](const Shape& s, Dims g, int) {
          const SplitWords w = words_split(s, g);
          return std::max(w.producer, w.consumer);
        },
    .make = [](const Plan& p, MPI_Comm comm) -> std::unique_ptr<Attention> {
      return std::make_unique<AttnSplit>(p, comm);
    },
};

}  // namespace algs

}  // namespace attn

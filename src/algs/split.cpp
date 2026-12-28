// Split 3D (T = 1) and Pipelined Split 3D (T > 1): producers compute exp(S - rowmax) for S = Q K^T on their shard,
// consumers gather it and compute the row sums and exp(S) V.
//
// Balanced Split (split-bal): the consumer receives the S shard on top of what its producer receives. To even this
// out, the first `head` rows of every row block of O are not reduce-scattered among the consumers (i,.,k)' but sent,
// normalised, to the producers (i,.,k), which sum the p2 contributions; `head` comes from the cost model
// (split_producer_rows). All consumers use the same row max (taken on the producers' shards), so the producers only
// add.
#include <algorithm>
#include <array>
#include <cmath>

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

class AttnSplit final : public Attention {
 public:
  AttnSplit(const Plan& p, MPI_Comm comm, bool balanced)
      : Attention(p),
        T_(p.T),
        block_rows_(p.shape.n / p.T),
        L_(make_layout3d(p.shape, p.grid, block_rows_)),
        head_(balanced ? split_producer_rows(p.shape, p.grid, p.T) : 0),
        share_(head_ / p.grid.p2),
        tail_(L_.a_chunk - share_),
        pair_(Comm::dup(comm, timers_)),
        back_(Comm::dup(comm, timers_)),
        role_(split_role(pair_.rank())),
        partner_(split_partner(pair_.rank())),
        g_(make_group_grid(comm, role_, p.grid, p.map, timers_)) {
    const auto [i, j, k] = g_.at;
    for (auto& s : shard_) s = DeviceMat<float>(L_.s_rows, L_.b);
    // The other group's (i,.,k) fibre, in pair_ ranks: partners of this group's cj members.
    for (int r : g_.cj.ranks_in(pair_)) fibre_partners_.push_back(split_partner(r));
    if (share_) connect_back();
    const int64_t row0 = i * L_.a;  // within a pipeline block
    if (role_ == Role::producer) {
      k_blk_ = {j * L_.b + i * L_.b_chunk, L_.b_chunk, k * L_.c1, L_.c1};
      k_own_ = DeviceMat<float>(k_blk_.rows, k_blk_.cols);
      for (int b = 0; b < T_; ++b) {
        q_blk_.push_back({b * block_rows_ + row0 + j * L_.a_chunk, L_.a_chunk, k * L_.c1, L_.c1});
        q_own_.emplace_back(L_.a_chunk, L_.c1);
        if (share_) {
          o_back_.emplace_back(head_, L_.c2);  // p2 contributions of share_ rows each
          o_own_.emplace_back(share_, L_.c2);
          out_.push_back({b * block_rows_ + row0 + j * share_, share_, k * L_.c2, L_.c2});
        }
      }
      k_ = DeviceMat<float>(L_.b, L_.c1);
      q_ = DeviceMat<float>(L_.a, L_.c1);
      s_ = DeviceMat<float>(L_.a, L_.b);
      max_ = DeviceMat<float>(L_.s_rows, 1);
    } else {
      v_blk_ = {j * L_.b + i * L_.b_chunk, L_.b_chunk, k * L_.c2, L_.c2};
      v_own_ = DeviceMat<float>(v_blk_.rows, v_blk_.cols);
      v_ = DeviceMat<float>(L_.b, L_.c2);
      s_ = DeviceMat<float>(L_.a, L_.b);
      o_partial_ = DeviceMat<float>(L_.a, L_.c2);
      if (share_)
        for (auto& st : o_stage_) st = DeviceMat<float>(head_, L_.c2);
      for (int b = 0; b < T_; ++b)
        if (tail_) {
          o_own_.emplace_back(tail_, L_.c2);
          out_.push_back({b * block_rows_ + row0 + head_ + j * tail_, tail_, k * L_.c2, L_.c2});
        }
      sum_ = DeviceMat<float>(L_.a, 1);
    }
  }

  Role role() const override { return role_; }

  std::vector<InputSlot> inputs() override {
    if (role_ == Role::consumer) return {{Array::V, v_blk_, v_own_.ptr()}};
    std::vector<InputSlot> slots{{Array::K, k_blk_, k_own_.ptr()}};
    for (int b = 0; b < T_; ++b) slots.push_back({Array::Q, q_blk_[b], q_own_[b].ptr()});
    return slots;
  }

  void run() override {
    role_ == Role::producer ? run_producer() : run_consumer();
    timers_.block = -1;
  }

  std::vector<OutputPiece> output() const override {
    std::vector<OutputPiece> pieces;
    for (size_t b = 0; b < out_.size(); ++b) pieces.push_back({out_[b], o_own_[b].ptr()});
    return pieces;
  }

 private:
  int back_tag(int b) const { return T_ + b; }  // O rows handed back; tags 0 .. T-1 are the S shards

  // NCCL connects a pair of ranks on their first send / receive, and the caller blocks until the peer makes its
  // matching call. The producers post their receives of returned O rows before the loop, but the consumers send
  // them only after their blocks, so connecting then would deadlock. Connect every (consumer, producer) pair of
  // the fibre now, one perfect matching per round: in round r consumer j sends to producer (j + r) mod p2.
  void connect_back() {
    const int p2 = g_.dims.p2, j = g_.cj.rank();
    DeviceMat<float> ping(1, 1);
    for (int r = 0; r < p2; ++r) {
      Request q = role_ == Role::consumer
                      ? back_.isend(ping.ptr(), 1, fibre_partners_[(j + r) % p2], 3 * T_, Phase::O)
                      : back_.irecv(ping.ptr(), 1, fibre_partners_[(j - r + p2) % p2], 3 * T_, Phase::O, false);
      back_.wait(q);
    }
  }

  void run_producer() {
    // Returned O rows of block b are received from the start of block b + 2 on (and after the loop for the last
    // two). A receive posted earlier would wait on consumers that still need this producer's hand-offs, and NCCL
    // does not guarantee that kernels of different communicators run at the same time on a GPU: posted before the
    // loop it deadlocked. By block b + 2 the hand-offs b and b + 1 those consumers need are already sent.
    std::vector<Request> back;
    auto post_back = [&](int b) {
      for (int src = 0; share_ && src < g_.dims.p2; ++src)
        back.push_back(back_.irecv(o_back_[b].ptr() + src * share_ * L_.c2, share_ * L_.c2, fibre_partners_[src],
                                   back_tag(b), Phase::O, true));
    };
    g_.ci.allgather(k_own_.ptr(), k_.ptr(), k_own_.size(), Phase::K);
    for (int b = 0; b < T_; ++b) {
      timers_.block = b;
      if (b >= 2) post_back(b - 2);
      auto& shard = shard_[b % 2];
      g_.cj.allgather(q_own_[b].ptr(), q_.ptr(), q_own_[b].size(), Phase::Q);
      {
        Timed _(timers_, "gemm_s");
        gemm_nt(L_.a, L_.b, L_.c1, 1.f / std::sqrt(float(plan().shape.d1)), q_.ptr(), L_.c1, k_.ptr(), L_.c1, 0.f,
                s_.ptr(), L_.b);
      }
      pair_.wait(req_[b % 2]);  // shard buffer from block b-2 must be sent before reuse
      g_.ck.reduce_scatter(s_.ptr(), shard.ptr(), shard.size(), Phase::S_rs);
      softmax_exp(g_.cj, shard.ptr(), L_.s_rows, L_.b, max_.ptr(), timers_);  // the producer sends exp(S - max)
      req_[b % 2] = pair_.isend(shard.ptr(), shard.size(), partner_, b, Phase::S_handoff);
    }
    for (int b = std::max(0, T_ - 2); b < T_; ++b) post_back(b);
    for (auto& r : req_) pair_.wait(r);
    for (int b = 0; share_ && b < T_; ++b) {
      timers_.block = b;
      for (int src = 0; src < g_.dims.p2; ++src) back_.wait(back[size_t(b * g_.dims.p2 + src)]);
      Timed _(timers_, "sum_o");
      copy_device(o_own_[b].ptr(), o_back_[b].ptr(), o_own_[b].bytes());
      for (int src = 1; src < g_.dims.p2; ++src)
        add_inplace(share_ * L_.c2, o_back_[b].ptr() + src * share_ * L_.c2, o_own_[b].ptr());
    }
  }

  void run_consumer() {
    req_[0] = pair_.irecv(shard_[0].ptr(), shard_[0].size(), partner_, 0, Phase::S_handoff, true);
    g_.ci.allgather(v_own_.ptr(), v_.ptr(), v_own_.size(), Phase::V);
    // Returned O rows go out from a double buffer: before reusing it, block b waits only for block b - 2's sends,
    // whose receives the producers post when they start block b (before the hand-off b that this block needed).
    std::array<std::vector<Request>, 2> back;
    for (int b = 0; b < T_; ++b) {
      timers_.block = b;
      auto& shard = shard_[b % 2];
      pair_.wait(req_[b % 2]);
      if (b + 1 < T_)
        req_[(b + 1) % 2] =
            pair_.irecv(shard_[(b + 1) % 2].ptr(), shard.size(), partner_, b + 1, Phase::S_handoff, true);
      g_.ck.allgather(shard.ptr(), s_.ptr(), shard.size(), Phase::S_ag);
      softmax_v_reduce(g_.cj, s_, v_, o_partial_, sum_.ptr(), tail_ ? o_own_[b].ptr() : nullptr, timers_, head_);
      if (!share_) continue;
      auto& sent = back[b % 2];
      for (auto& r : sent) back_.wait(r);  // block b - 2's rows have left the stage buffer
      sent.clear();
      auto& stage = o_stage_[b % 2];
      { Timed _(timers_, "stage_o"); copy_device(stage.ptr(), o_partial_.ptr(), stage.bytes()); }
      for (int dst = 0; dst < g_.dims.p2; ++dst)
        sent.push_back(back_.isend(stage.ptr() + dst * share_ * L_.c2, share_ * L_.c2, fibre_partners_[dst],
                                   back_tag(b), Phase::O));
    }
    for (auto& sent : back)
      for (auto& r : sent) back_.wait(r);
  }

  int T_;
  int64_t block_rows_;
  Layout3D L_;
  int64_t head_;   // O rows per row block finished by the producers (0 for plain Split)
  int64_t share_;  // ... of which each producer owns share_ = head_ / p2
  int64_t tail_;   // O rows per row block owned by each consumer
  Comm pair_;
  Comm back_;  // O rows handed back (split-bal): its own communicator, so its receives, posted before the loop,
              // never queue in front of the S hand-off (NCCL runs one communicator's operations in order)
  Role role_;
  int partner_;
  Grid g_;
  std::vector<int> fibre_partners_;  // pair_ ranks of the other group's (i, j', k) for j' = 0 .. p2-1
  std::array<DeviceMat<float>, 2> shard_;
  std::array<Request, 2> req_;
  Block k_blk_, v_blk_;
  std::vector<Block> q_blk_, out_;
  DeviceMat<float> k_own_, k_, q_, s_, v_own_, v_, o_partial_;
  std::vector<DeviceMat<float>> q_own_, o_own_, o_back_;
  std::array<DeviceMat<float>, 2> o_stage_;  // consumer: normalised O rows on their way back, double-buffered
  DeviceMat<float> max_, sum_;
};

void validate_split(const Shape& s, Dims g, int T) { make_layout3d(s, g, exact_div(s.n, T, "n / T")); }

}  // namespace

namespace algs {

const AlgorithmSpec split{
    .name = "split",
    .description = "Split 3D (T = 1) / Pipelined Split 3D (T > 1); grid is per group of P/2 ranks",
    .groups = 2,
    .pipelined = true,
    .allows = [](Dims) { return true; },
    .validate = validate_split,
    .words =
        [](const Shape& s, Dims g, int, int) {
          const SplitWords w = words_split(s, g);
          return std::max(w.producer, w.consumer);
        },
    .make = [](const Plan& p, MPI_Comm comm) -> std::unique_ptr<Attention> {
      return std::make_unique<AttnSplit>(p, comm, false);
    },
};

const AlgorithmSpec split_bal{
    .name = "split-bal",
    .description = "Split 3D with balanced words: producers finish part of O (split_producer_rows)",
    .groups = 2,
    .pipelined = true,
    .allows = [](Dims) { return true; },
    .validate = validate_split,
    .words =
        [](const Shape& s, Dims g, int, int T) {
          const int64_t block_rows = s.n / (int64_t(T) * g.p1);  // exact: validate_split ran first
          const SplitWords w = words_split(s, g, double(split_producer_rows(s, g, T)) / double(block_rows));
          return std::max(w.producer, w.consumer);
        },
    .make = [](const Plan& p, MPI_Comm comm) -> std::unique_ptr<Attention> {
      return std::make_unique<AttnSplit>(p, comm, true);
    },
};

}  // namespace algs

}  // namespace attn

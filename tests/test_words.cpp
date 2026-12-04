#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>

#include "bench/harness.hpp"
#include "check.hpp"

using namespace attn;

namespace {

using Words = std::array<double, num_phases>;

double c(int r, double N) { return (1.0 - 1.0 / r) * N; }  // all-gather / reduce-scatter among r

// Closed forms from the cost model (research notes §6), per rank.
Words expected_3d(const Shape& p, Dims g) {
  const double n = p.n, d1 = p.d1, d2 = p.d2;
  Words w{};
  w[int(Phase::Q)] = c(g.p2, n * d1 / (g.p1 * g.p3));
  w[int(Phase::K)] = c(g.p1, n * d1 / (g.p2 * g.p3));
  w[int(Phase::V)] = c(g.p1, n * d2 / (g.p2 * g.p3));
  w[int(Phase::S_rs)] = c(g.p3, n * n / (g.p1 * g.p2));
  w[int(Phase::S_ag)] = c(g.p3, n * n / (g.p1 * g.p2));
  w[int(Phase::O)] = c(g.p2, n * d2 / (g.p1 * g.p3));
  // max all-reduce on the S shard (n / (p1 p3) rows), sum all-reduce on the gathered block (n / p1 rows)
  w[int(Phase::rowstat)] = 2 * c(g.p2, n / (g.p1 * g.p3)) + 2 * c(g.p2, n / g.p1);
  return w;
}

// theta: fraction of each row block of O finished by the producers (balanced Split), 0 for plain Split.
Words expected_split(const Shape& p, Dims g, Role role, double theta) {
  const double n = p.n, d1 = p.d1, d2 = p.d2;
  Words w{};
  if (role == Role::producer) {
    w[int(Phase::Q)] = c(g.p2, n * d1 / (g.p1 * g.p3));
    w[int(Phase::K)] = c(g.p1, n * d1 / (g.p2 * g.p3));
    w[int(Phase::S_rs)] = c(g.p3, n * n / (g.p1 * g.p2));
    w[int(Phase::rowstat)] = 2 * c(g.p2, n / (g.p1 * g.p3));  // max all-reduce on the shard
    w[int(Phase::O)] = theta * n * d2 / (g.p1 * g.p3);         // its rows, from all p2 consumers
  } else {
    w[int(Phase::S_handoff)] = n * n / (g.p1 * g.p2 * g.p3);
    w[int(Phase::S_ag)] = c(g.p3, n * n / (g.p1 * g.p2));
    w[int(Phase::V)] = c(g.p1, n * d2 / (g.p2 * g.p3));
    w[int(Phase::O)] = (1 - theta) * c(g.p2, n * d2 / (g.p1 * g.p3));
    w[int(Phase::rowstat)] = 2 * c(g.p2, n / g.p1);  // sum all-reduce
  }
  return w;
}

Words expected_ring(const Shape& p, int P) {
  Words w{};
  w[int(Phase::ring_kv)] = c(P, double(p.n) * (p.d1 + p.d2));
  return w;
}

// Inter-node words with ATTN_RANKS_PER_NODE = rpn (node = world rank / rpn), worked out from the grid mapping alone:
// a phase's words are inter-node if its fibre (ci, cj or ck) spans nodes, or if its point-to-point source is on
// another node. `group_rank` / `world_of` translate between a group's grid ranks and world ranks (Split's groups).
enum Axis { I, J, K };

bool fibre_spans(int me, Dims d, const std::string& map, Axis axis, int rpn, const std::function<int(int)>& world_of) {
  const Coords at = coords_of(me, d, map);
  for (int g = 0; g < d.size(); ++g) {
    const Coords x = coords_of(g, d, map);
    const bool member = (axis == I || x.i == at.i) && (axis == J || x.j == at.j) && (axis == K || x.k == at.k);
    if (member && world_of(g) / rpn != world_of(me) / rpn) return true;
  }
  return false;
}

Words expected_inter(const Plan& p, Role role, int world, int P, int rpn, const Words& all) {
  Words w{};
  auto take = [&](Phase ph, bool inter) { w[int(ph)] = inter ? all[int(ph)] : 0; };
  if (p.alg == "ring") {
    take(Phase::ring_kv, (world + P - 1) % P / rpn != world / rpn);
    return w;
  }
  const bool split = p.alg == "split" || p.alg == "split-bal";
  const int me = split ? world / 2 : world;  // Split: producer / consumer pairs are world ranks (2g, 2g+1)
  const int offset = split && role == Role::consumer ? 1 : 0;
  const auto world_of = [&](int g) { return split ? 2 * g + offset : g; };
  const bool si = fibre_spans(me, p.grid, p.map, I, rpn, world_of);
  const bool sj = fibre_spans(me, p.grid, p.map, J, rpn, world_of);
  const bool sk = fibre_spans(me, p.grid, p.map, K, rpn, world_of);
  take(Phase::Q, sj), take(Phase::O, sj), take(Phase::rowstat, sj);
  take(Phase::K, si), take(Phase::V, si);
  take(Phase::S_rs, sk), take(Phase::S_ag, sk);
  take(Phase::S_handoff, (world ^ 1) / rpn != world / rpn);
  if (p.alg == "split-bal" && role == Role::producer) {
    // Its O rows come point-to-point from the consumers 2g' + 1 of its cj fibre's members g', a 1/p2 share each.
    const Coords at = coords_of(me, p.grid, p.map);
    int remote = 0;
    for (int g = 0; g < p.grid.size(); ++g) {
      const Coords x = coords_of(g, p.grid, p.map);
      if (x.i == at.i && x.k == at.k && (2 * g + 1) / rpn != world / rpn) ++remote;
    }
    w[int(Phase::O)] = all[int(Phase::O)] * remote / p.grid.p2;
  }
  return w;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rc;
  {
    test::Suite s;
    const char* rpn_env = std::getenv("ATTN_RANKS_PER_NODE");
    const int rpn = rpn_env && *rpn_env ? std::stoi(rpn_env) : 0;  // 0: inter-node words are not checked
    if (rpn) s.log("checking inter-node words with " + std::to_string(rpn) + " ranks per node");
    std::map<std::string, Words> split_by_grid;  // words must not depend on T
    for (const test::Case& c : test::sanity_cases(s.size)) {
      auto alg = c.build(s);
      if (!alg) continue;
      bench::run_timed(*alg, MPI_COMM_WORLD);
      const Timers& t = alg->timers();
      const Plan& p = alg->plan();
      const bool split = p.alg == "split" || p.alg == "split-bal";
      const double theta = p.alg == "split-bal" ? double(split_producer_rows(p.shape, p.grid, p.T)) /
                                                      double(p.shape.n / (p.T * p.grid.p1))
                                                : 0.0;
      const Words want = p.alg == "ring" ? expected_ring(p.shape, s.size)
                         : split         ? expected_split(p.shape, p.grid, alg->role(), theta)
                                         : expected_3d(p.shape, p.grid);
      bool ok = true;
      for (int ph = 0; ph < num_phases; ++ph) {
        const bool match = std::abs(t.words[ph] - want[ph]) <= 1e-9 * std::max(1.0, want[ph]);
        ok = ok && match;
        s.expect(match, c.describe() + " role " + name(alg->role()) + " phase " +
                            std::string(phase_names[ph]) + ": got " + std::to_string(t.words[ph]) + ", want " +
                            std::to_string(want[ph]));
      }
      if (rpn) {
        const Words inter = expected_inter(p, alg->role(), s.rank, s.size, rpn, want);
        for (int ph = 0; ph < num_phases; ++ph) {
          const bool match = std::abs(t.words_inter[ph] - inter[ph]) <= 1e-9 * std::max(1.0, inter[ph]);
          ok = ok && match;
          s.expect(match, c.describe() + " role " + name(alg->role()) + " phase " + std::string(phase_names[ph]) +
                              ": inter-node " + std::to_string(t.words_inter[ph]) + ", want " +
                              std::to_string(inter[ph]));
        }
      }
      double words = 0, busiest = 0;
      for (int ph = 0; ph < num_phases; ++ph)
        if (ph != int(Phase::rowstat)) words += t.words[ph];
      MPI_Allreduce(&words, &busiest, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      const double predicted = p.words;
      s.expect(std::abs(busiest - predicted) <= 1e-9 * predicted,
               c.describe() + ": busiest rank received " + std::to_string(busiest) + " words, cost model says " +
                   std::to_string(predicted));
      if (p.alg == "split") {
        const std::string key = p.grid.str() + name(alg->role());
        if (!split_by_grid.count(key)) split_by_grid[key] = t.words;
        s.expect(split_by_grid[key] == t.words, c.describe() + ": words depend on T");
      }
      s.log((ok ? "ok    " : "FAIL  ") + c.describe() + (theta > 0 ? " theta " + std::to_string(theta) : ""));
    }
    rc = s.finish();
  }
  MPI_Finalize();
  return rc;
}

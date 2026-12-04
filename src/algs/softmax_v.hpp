#pragma once
#include "attn/comm.hpp"
#include "attn/timers.hpp"
#include "attn/device.hpp"

namespace attn {

// The softmax is split in two so the exponentials can be taken on the 1/p3-size S shard (after the reduce-scatter
// over k, before the all-gather), instead of p3 times on the gathered block:
//
//   softmax_exp:      row max over cj, then shard := exp(shard - max). `max` needs `rows` entries.
//   softmax_v_reduce: on the gathered exp(S) block: row sums over cj, O_partial = exp(S) V, reduce-scatter over cj
//                     into o_owned, divide by the row sums. `sum` needs s.rows entries. The first `head` rows are
//                     not reduce-scattered: they are normalised in o_partial and left to the caller (balanced Split).
// All pointers are device memory.
void softmax_exp(Comm& cj, float* shard, int64_t rows, int64_t keys, float* max, Timers& t);
void softmax_v_reduce(Comm& cj, const DeviceMat<float>& s, const DeviceMat<float>& v,
                      DeviceMat<float>& o_partial, float* sum, float* o_owned, Timers& t, int64_t head = 0);

}  // namespace attn

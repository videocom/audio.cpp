#pragma once

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

// Reads word times off FuseAlign's two heatmaps (one row of per-frame logits per word, for its start and its end).
// The reference takes each row's best frame on its own, so neighbouring words can overlap or swap places; forcing
// them into order afterwards squeezes every word behind a late one to zero length.
namespace engine::community_models::fusealign {

// Expected start and end of a word in milliseconds from the clip start, from another source.
using ExpectedMs = std::optional<std::pair<double, double>>;

// Costs are in logits, the unit of the heatmaps.
struct OrderedDecodeOptions {
    double min_word_ms = 20.0;  // shortest word (less when the clip is too short for its words)
    double gap_cost = 6.0;      // for any space between two words, whatever its length
    // Pull of a word the model is unsure of to its expected time: per ms beyond free_ms, times 1 - presence.
    double pull_per_ms = 0.04;
    double pull_free_ms = 200.0;
};

// Start and end frame of every word: the best total logit in which the words keep their order without overlapping
// (Viterbi, O(frames x words)). `start_rows` and `end_rows` hold words x frames logits; no word uses a non-finite one,
// and it throws when that leaves no placement. `presence` and `expected` have one entry per word.
std::vector<std::pair<int64_t, int64_t>> decode_in_order(
    const std::vector<float> & start_rows,
    const std::vector<float> & end_rows,
    int64_t frames,
    double ms_per_frame,
    const std::vector<float> & presence,
    const std::vector<ExpectedMs> & expected,
    const OrderedDecodeOptions & options = {});

}  // namespace engine::community_models::fusealign

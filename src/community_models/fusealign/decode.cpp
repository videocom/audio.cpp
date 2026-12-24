#include "engine/community_models/fusealign/decode.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace engine::community_models::fusealign {
namespace {

constexpr double kImpossible = -std::numeric_limits<double>::infinity();

double usable(float logit) {
    return std::isfinite(logit) ? static_cast<double>(logit) : kImpossible;
}

}  // namespace

std::vector<std::pair<int64_t, int64_t>> decode_in_order(
    const std::vector<float> & start_rows,
    const std::vector<float> & end_rows,
    int64_t frames,
    double ms_per_frame,
    const std::vector<float> & presence,
    const std::vector<ExpectedMs> & expected,
    const OrderedDecodeOptions & options) {
    const size_t words = presence.size();
    const auto F = static_cast<size_t>(std::max<int64_t>(frames, 0));
    if (expected.size() != words || start_rows.size() != words * F || end_rows.size() != words * F ||
        F > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("FuseAlign decoding needs one start row, end row, presence and expected time per word");
    }
    if (words == 0) {
        return {};
    }
    if (F == 0 || !(ms_per_frame > 0.0)) {
        throw std::invalid_argument("FuseAlign decoding needs frames");
    }
    for (const auto & at : expected) {
        if (at && !(std::isfinite(at->first) && std::isfinite(at->second))) {
            throw std::invalid_argument("FuseAlign decoding needs finite expected times");
        }
    }
    const size_t min_word = std::min(static_cast<size_t>(std::llround(options.min_word_ms / ms_per_frame)), (F - 1) / words);

    // before[t]: best total of the earlier words when the next word starts at t.
    // ended[t]: best total up to the current word when it ends at t.
    std::vector<double> before(F, 0.0);
    std::vector<double> ended(F);
    std::vector<int32_t> start_of(words * F, 0);    // the current word's start, given its end
    std::vector<int32_t> end_before(words * F, 0);  // the current word's end, given the next word's start
    for (size_t i = 0; i < words; ++i) {
        const float * start_row = &start_rows[i * F];
        const float * end_row = &end_rows[i * F];
        const double unsure = 1.0 - std::clamp(std::isfinite(presence[i]) ? static_cast<double>(presence[i]) : 0.0, 0.0, 1.0);
        const auto pull = [&](size_t t, double at) {
            return options.pull_per_ms * unsure *
                std::max(0.0, std::abs(static_cast<double>(t) * ms_per_frame - at) - options.pull_free_ms);
        };
        double best = kImpossible;
        size_t best_at = 0;
        for (size_t t = 0; t < F; ++t) {
            if (t < min_word) {
                ended[t] = kImpossible;
                continue;
            }
            const size_t s = t - min_word;
            const double start = before[s] + usable(start_row[s]) - (expected[i] ? pull(s, expected[i]->first) : 0.0);
            if (start >= best) {
                best = start;
                best_at = s;
            }
            ended[t] = best + usable(end_row[t]) - (expected[i] ? pull(t, expected[i]->second) : 0.0);
            start_of[i * F + t] = static_cast<int32_t>(best_at);
        }
        best = kImpossible;
        best_at = 0;
        for (size_t t = 0; t < F; ++t) {  // the next word starts at t: right at this word's end, or after a gap
            const bool gap = best - options.gap_cost > ended[t];
            before[t] = gap ? best - options.gap_cost : ended[t];
            end_before[i * F + t] = static_cast<int32_t>(gap ? best_at : t);
            if (ended[t] >= best) {
                best = ended[t];
                best_at = t;
            }
        }
    }

    std::vector<std::pair<int64_t, int64_t>> out(words);
    auto end = static_cast<size_t>(std::max_element(ended.begin(), ended.end()) - ended.begin());
    if (!std::isfinite(ended[end])) {
        throw std::runtime_error("FuseAlign: no placement of the words has finite scores");
    }
    for (size_t i = words; i-- > 0;) {
        const auto start = static_cast<size_t>(start_of[i * F + end]);
        out[i] = {static_cast<int64_t>(start), static_cast<int64_t>(end)};
        if (i > 0) {
            end = static_cast<size_t>(end_before[(i - 1) * F + start]);
        }
    }
    return out;
}

}  // namespace engine::community_models::fusealign

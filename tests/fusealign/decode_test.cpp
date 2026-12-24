// FuseAlign's ordered decoding against an exhaustive search and on the cases it exists for.
#include "engine/community_models/fusealign/decode.h"
#include "test_assert.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fa = engine::community_models::fusealign;

using engine::test::require;
using engine::test::require_eq;

using Spans = std::vector<std::pair<int64_t, int64_t>>;

struct Problem {
    int64_t frames = 0;
    double ms_per_frame = 1.0;
    std::vector<float> starts, ends;  // words x frames
    std::vector<float> presence;
    std::vector<fa::ExpectedMs> expected;
    fa::OrderedDecodeOptions options;

    Spans decode() const {
        return fa::decode_in_order(starts, ends, frames, ms_per_frame, presence, expected, options);
    }
    double pull(size_t word, int64_t frame, double at) const {
        return options.pull_per_ms * (1.0 - presence[word]) *
            std::max(0.0, std::abs(static_cast<double>(frame) * ms_per_frame - at) - options.pull_free_ms);
    }
    double total(const Spans & spans) const {
        double sum = 0.0;
        for (size_t i = 0; i < spans.size(); ++i) {
            const auto [s, e] = spans[i];
            const auto row = i * static_cast<size_t>(frames);
            sum += starts[row + static_cast<size_t>(s)] + ends[row + static_cast<size_t>(e)];
            if (expected[i]) {
                sum -= pull(i, s, expected[i]->first) + pull(i, e, expected[i]->second);
            }
            if (i > 0 && s > spans[i - 1].second) {
                sum -= options.gap_cost;
            }
        }
        return sum;
    }
    double best_total(int64_t min_word, Spans & chosen) const {
        if (chosen.size() == presence.size()) {
            return total(chosen);
        }
        double best = -std::numeric_limits<double>::infinity();
        for (int64_t s = chosen.empty() ? 0 : chosen.back().second; s < frames; ++s) {
            for (int64_t e = s + min_word; e < frames; ++e) {
                chosen.emplace_back(s, e);
                best = std::max(best, best_total(min_word, chosen));
                chosen.pop_back();
            }
        }
        return best;
    }
};

// `words` rows of -10 with a peak at each (start, end).
Problem peaks(int64_t frames, const Spans & at, float height) {
    Problem p;
    p.frames = frames;
    p.starts.assign(at.size() * static_cast<size_t>(frames), -10.0F);
    p.ends = p.starts;
    for (size_t i = 0; i < at.size(); ++i) {
        p.starts[i * static_cast<size_t>(frames) + static_cast<size_t>(at[i].first)] = height;
        p.ends[i * static_cast<size_t>(frames) + static_cast<size_t>(at[i].second)] = height;
    }
    p.presence.assign(at.size(), 1.0F);
    p.expected.assign(at.size(), std::nullopt);
    return p;
}

void require_spans(const Spans & actual, const Spans & expected, const std::string & label) {
    require_eq(actual.size(), expected.size(), label + ": word count");
    for (size_t i = 0; i < actual.size(); ++i) {
        require(actual[i] == expected[i], label + ": word " + std::to_string(i) + " got " +
            std::to_string(actual[i].first) + "-" + std::to_string(actual[i].second));
    }
}

void require_throws(const Problem & problem, const std::string & label) {
    bool threw = false;
    try {
        problem.decode();
    } catch (const std::exception &) {
        threw = true;
    }
    require(threw, label + " is rejected");
}

void test_against_exhaustive_search() {
    std::mt19937 rng(7);
    std::normal_distribution<float> logit(-3.0F, 4.0F);
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    for (int trial = 0; trial < 300; ++trial) {
        Problem p;
        p.frames = 7 + trial % 6;
        p.ms_per_frame = trial % 2 == 0 ? 1.0 : 2.0;
        const size_t words = 1 + static_cast<size_t>(trial) % 3;
        for (size_t i = 0; i < words * static_cast<size_t>(p.frames); ++i) {
            p.starts.push_back(logit(rng));
            p.ends.push_back(logit(rng));
        }
        for (size_t i = 0; i < words; ++i) {
            p.presence.push_back(unit(rng));
            const double at = unit(rng) * static_cast<double>(p.frames) * p.ms_per_frame;
            p.expected.push_back(unit(rng) < 0.3F ? fa::ExpectedMs{} : fa::ExpectedMs{{at, at + 2.0}});
        }
        p.options.min_word_ms = 2.0;
        p.options.gap_cost = trial % 5;
        p.options.pull_per_ms = 1.0;
        p.options.pull_free_ms = 1.0;
        const auto min_word = static_cast<int64_t>(std::llround(2.0 / p.ms_per_frame));
        const Spans spans = p.decode();
        for (size_t i = 0; i < words; ++i) {
            require(spans[i].second - spans[i].first >= min_word, "shortest word");
            require(i == 0 || spans[i].first >= spans[i - 1].second, "words stay in order");
        }
        Spans chosen;
        require(std::abs(p.total(spans) - p.best_total(min_word, chosen)) < 1e-3, "best total");
    }
}

void test_late_word_does_not_crush_the_next() {
    // Word 0's highest end is far too late (after word 2), its second-best is right.
    const Spans truth = {{100, 200}, {200, 300}, {350, 450}};
    Problem p = peaks(1000, truth, 5.0F);
    p.ends[900] = 6.0F;
    require_spans(p.decode(), truth, "late end");
}

void test_unsure_word_stays_near_its_expected_time() {
    // The same word sounds slightly better 600 ms away.
    Problem p = peaks(1000, {{100, 150}}, 5.0F);
    p.starts[700] = p.ends[750] = 6.0F;
    p.expected[0] = std::make_pair(110.0, 160.0);
    require_spans(p.decode(), {{700, 750}}, "a sure word goes where the model says");
    p.presence[0] = 0.2F;
    require_spans(p.decode(), {{100, 150}}, "an unsure word stays");
    p.expected[0] = std::nullopt;
    require_spans(p.decode(), {{700, 750}}, "no expected time, no pull");
}

void test_edges() {
    require(peaks(10, {}, 5.0F).decode().empty(), "no words");
    // 5 words in 11 frames: the shortest word shrinks to 2 frames.
    Problem tight = peaks(11, Spans(5, {5, 5}), 5.0F);
    const Spans spans = tight.decode();
    for (size_t i = 0; i < spans.size(); ++i) {
        require_eq(spans[i].second - spans[i].first, int64_t{2}, "tight word length");
        require_eq(spans[i].first, static_cast<int64_t>(2 * i), "tight word start");
    }
    Problem crowded = peaks(3, Spans(5, {1, 1}), 5.0F);  // more words than frames
    require_eq(crowded.decode().size(), size_t{5}, "crowded clip");
    Problem broken = peaks(100, {{20, 60}}, 5.0F);
    broken.starts[5] = std::numeric_limits<float>::infinity();
    broken.ends[90] = std::numeric_limits<float>::quiet_NaN();
    require_spans(broken.decode(), {{20, 60}}, "non-finite logits never win");
    // The only finite start scores far below anything else and is still the one to use.
    std::fill(broken.starts.begin(), broken.starts.end(), std::numeric_limits<float>::quiet_NaN());
    broken.starts[7] = -1e7F;
    require_spans(broken.decode(), {{7, 60}}, "only finite start");
    broken.starts[7] = std::numeric_limits<float>::quiet_NaN();
    require_throws(broken, "no finite start");
    Problem lost = peaks(100, {{20, 60}}, 5.0F);
    lost.expected[0] = std::make_pair(std::numeric_limits<double>::infinity(), 60.0);
    require_throws(lost, "non-finite expected time");
}

}  // namespace

int main() {
    try {
        test_against_exhaustive_search();
        test_late_word_does_not_crush_the_next();
        test_unsure_word_stays_near_its_expected_time();
        test_edges();
        std::cout << "fusealign_decode_test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "fusealign_decode_test: %s\n", error.what());
        return 1;
    }
}

#include "engine/framework/core/progress.h"

#include <algorithm>
#include <exception>
#include <utility>

namespace engine::core {
namespace {

thread_local RunProgressState * t_state = nullptr;
thread_local double t_begin = 0.0;
thread_local double t_end = 1.0;

}  // namespace

RunProgressScope::RunProgressScope(std::shared_ptr<RunProgressState> state)
    : state_(std::move(state)), previous_state_(t_state), previous_begin_(t_begin), previous_end_(t_end) {
    if (state_ != nullptr) {
        state_->fraction.store(0.0, std::memory_order_relaxed);
    }
    t_state = state_.get();
    t_begin = 0.0;
    t_end = 1.0;
}

RunProgressScope::~RunProgressScope() {
    t_state = previous_state_;
    t_begin = previous_begin_;
    t_end = previous_end_;
}

RunProgressStage::RunProgressStage(double begin, double end) noexcept
    : outer_begin_(t_begin), outer_end_(t_end), exceptions_(std::uncaught_exceptions()) {
    const double width = outer_end_ - outer_begin_;
    t_begin = outer_begin_ + width * std::clamp(begin, 0.0, 1.0);
    t_end = outer_begin_ + width * std::clamp(end, 0.0, 1.0);
}

RunProgressStage RunProgressStage::item(size_t index, size_t count) noexcept {
    const double share = 1.0 / static_cast<double>(std::max<size_t>(1, count));
    return RunProgressStage(share * static_cast<double>(index), share * static_cast<double>(index + 1));
}

RunProgressStage::~RunProgressStage() {
    if (std::uncaught_exceptions() == exceptions_) {
        report_run_progress(1.0);
    }
    t_begin = outer_begin_;
    t_end = outer_end_;
}

void report_run_progress(double fraction) noexcept {
    if (t_state == nullptr || !(fraction >= 0.0)) {
        return;
    }
    const double value = t_begin + (t_end - t_begin) * std::min(fraction, 1.0);
    // Only the running thread writes, so a plain read and store keep it from going back.
    if (value > t_state->fraction.load(std::memory_order_relaxed)) {
        t_state->fraction.store(value, std::memory_order_relaxed);
    }
}

}  // namespace engine::core

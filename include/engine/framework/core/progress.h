#pragma once

#include <atomic>
#include <cstddef>
#include <memory>

namespace engine::core {

// How far one run has come, from 0 to 1. Written by the running thread, read from any thread.
struct RunProgressState {
    std::atomic<double> fraction{0.0};
};

// Makes `state` the progress of the runs on this thread and starts it at 0. With a null state, or
// outside a scope, report_run_progress does nothing.
class RunProgressScope {
public:
    explicit RunProgressScope(std::shared_ptr<RunProgressState> state);
    ~RunProgressScope();
    RunProgressScope(const RunProgressScope &) = delete;
    RunProgressScope & operator=(const RunProgressScope &) = delete;

private:
    std::shared_ptr<RunProgressState> state_;
    RunProgressState * previous_state_ = nullptr;
    double previous_begin_ = 0.0;
    double previous_end_ = 1.0;
};

// Narrows what the reports below it cover to the part [begin, end] of the enclosing stage, so a
// component reports its own 0 to 1 without knowing where it sits in the run. Reports `end` when it
// goes out of scope normally.
class RunProgressStage {
public:
    RunProgressStage(double begin, double end) noexcept;
    // The stage of item `index` out of `count` that take about equally long, such as text chunks.
    static RunProgressStage item(size_t index, size_t count) noexcept;
    ~RunProgressStage();
    RunProgressStage(const RunProgressStage &) = delete;
    RunProgressStage & operator=(const RunProgressStage &) = delete;

private:
    double outer_begin_ = 0.0;
    double outer_end_ = 1.0;
    int exceptions_ = 0;
};

// Reports how much of the current stage is done. Values outside 0 to 1 are clamped, and the run's
// progress never goes back.
void report_run_progress(double fraction) noexcept;

}  // namespace engine::core

#include "engine/framework/core/progress.h"
#include "test_assert.h"

#include <cmath>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>

namespace {

using engine::core::report_run_progress;
using engine::core::RunProgressScope;
using engine::core::RunProgressStage;
using engine::core::RunProgressState;
using engine::test::require;

bool at(const std::shared_ptr<RunProgressState> & state, double expected) {
    return std::abs(state->fraction.load() - expected) < 1e-9;
}

void test_reports_reach_only_the_active_run() {
    auto state = std::make_shared<RunProgressState>();
    report_run_progress(0.5);
    require(at(state, 0.0), "a report outside a run must do nothing");
    {
        RunProgressScope scope(state);
        report_run_progress(0.25);
        require(at(state, 0.25), "a report must reach the run");
        std::thread([] { report_run_progress(0.9); }).join();
        require(at(state, 0.25), "a report of another thread must not reach the run");
    }
    report_run_progress(0.75);
    require(at(state, 0.25), "the value must stay readable after the run");
    RunProgressScope scope(state);
    require(at(state, 0.0), "a new run must start at 0");
}

void test_progress_is_clamped_and_never_goes_back() {
    auto state = std::make_shared<RunProgressState>();
    RunProgressScope scope(state);
    report_run_progress(0.5);
    report_run_progress(0.25);
    require(at(state, 0.5), "progress must not go back");
    report_run_progress(std::nan(""));
    report_run_progress(-1.0);
    require(at(state, 0.5), "an invalid report must be ignored");
    report_run_progress(3.0);
    require(at(state, 1.0), "progress must not pass 1");
}

void test_stages_nest() {
    auto state = std::make_shared<RunProgressState>();
    RunProgressScope scope(state);
    {
        RunProgressStage half(0.0, 0.5);
        report_run_progress(0.5);
        require(at(state, 0.25), "a stage must scale its reports");
        {
            RunProgressStage quarter(0.5, 1.0);
            report_run_progress(0.5);
            require(at(state, 0.375), "a nested stage must scale within its parent");
        }
        require(at(state, 0.5), "a finished stage must report its end");
    }
    try {
        RunProgressStage rest(0.5, 1.0);
        throw std::runtime_error("stop");
    } catch (const std::runtime_error &) {
    }
    require(at(state, 0.5), "a stage left by an exception must not report its end");
    report_run_progress(0.75);
    require(at(state, 0.75), "the outer range must be restored");
    {
        const auto last = RunProgressStage::item(4, 5);
        report_run_progress(0.5);
        require(at(state, 0.9), "an item must cover its equal share");
    }
    require(at(state, 1.0), "the last item must end at 1");
}

}  // namespace

int main() try {
    test_reports_reach_only_the_active_run();
    test_progress_is_clamped_and_never_goes_back();
    test_stages_nest();
    return 0;
} catch (const std::exception & error) {
    std::cerr << "run_progress_test: " << error.what() << '\n';
    return 1;
}

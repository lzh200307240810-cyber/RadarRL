#include "recording/simulation_recorder.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>

namespace sim {
namespace {

std::filesystem::path output_path(const RecordingConfig& config) {
    if (!config.output.empty()) return std::filesystem::absolute(config.output);
    const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
    return std::filesystem::absolute("recordings") / ("simulation_" + std::to_string(stamp) + ".sqlite");
}

}  // namespace

SimulationRecorder::SimulationRecorder(const Scene& scene)
    : path_(output_path(scene.recording)), interval_(scene.recording.sample_every_ticks),
      checkpoint_interval_(scene.recording.checkpoint_every_ticks),
      capacity_(scene.recording.queue_capacity) {
    if (capacity_ == 0 || interval_ <= 0 || checkpoint_interval_ <= 0) {
        throw std::invalid_argument("recording intervals and queue capacity must be positive");
    }
    writer_ = std::jthread([this, &scene] {
        try {
            write_loop(scene);
        } catch (...) {
            std::lock_guard lock(mutex_);
            failure_ = std::current_exception();
            changed_.notify_all();
        }
    });
    // Complete all access to the initial scene and surface file errors before starting.
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return ready_ || failure_; });
    if (failure_) std::rethrow_exception(failure_);
}

SimulationRecorder::~SimulationRecorder() {
    if (!writer_.joinable()) return;
    try {
        close();
    } catch (const std::exception& error) {
        if (std::uncaught_exceptions() == 0) {
            std::cerr << "Recording failed: " << error.what() << '\n';
        }
    }
}

void SimulationRecorder::sample(std::int64_t tick, const EntityManager& entities, bool ends_episode) {
    const bool sample_due = ends_episode || tick % interval_ == 0;
    const bool checkpoint_due = ends_episode || tick % checkpoint_interval_ == 0;
    if (!sample_due && !checkpoint_due) return;
    RecordingFrame frame{episode_id_, tick, ends_episode, sequence_};
    if (sample_due) frame.states = entities.dynamic_states();
    if (checkpoint_due) frame.checkpoint = entities.snapshot();
    enqueue(std::move(frame));
    if (ends_episode) {
        ++episode_id_;
        sequence_ = 0;
    }
}

void SimulationRecorder::record_edit(std::int64_t tick, WorldEdit edit) {
    enqueue(RecordingEvent{episode_id_, tick, sequence_ + 1, std::move(edit)});
    ++sequence_;
}

void SimulationRecorder::enqueue(RecordingEntry entry) {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return pending_.size() < capacity_ || failure_ || closing_; });
    if (failure_) std::rethrow_exception(failure_);
    if (closing_) throw std::logic_error("recording already closed");
    pending_.push_back(std::move(entry));
    changed_.notify_one();
}

bool SimulationRecorder::take_batch(std::deque<RecordingEntry>& batch) {
    using namespace std::chrono_literals;
    batch.clear();
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return closing_ || !pending_.empty(); });
    // Limit latency at low sample rates and commit bursts in one transaction.
    changed_.wait_for(lock, 100ms, [this] {
        return closing_ || pending_.size() >= std::min<std::size_t>(32, capacity_);
    });
    pending_.swap(batch);
    changed_.notify_all();
    return !batch.empty();
}

void SimulationRecorder::close() {
    {
        std::lock_guard lock(mutex_);
        closing_ = true;
    }
    changed_.notify_all();
    if (writer_.joinable()) writer_.join();
    if (failure_) std::rethrow_exception(failure_);
}

}  // namespace sim

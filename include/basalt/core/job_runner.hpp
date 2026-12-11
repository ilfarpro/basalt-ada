// include/basalt/core/job_runner.hpp - one unit of background work at a time on a persistent worker thread.
#pragma once

#include "basalt/core/spin_wait.hpp"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace basalt::core {

// One unit of background work at a time, on a persistent worker thread (starting a thread per job costs more than
// the job's wake-up).  `join` waits for the job in flight.
class JobRunner {
public:
    JobRunner() = default;
    JobRunner(const JobRunner&) = delete;
    JobRunner& operator=(const JobRunner&) = delete;
    ~JobRunner() {
        join();
        if (th_.joinable()) {
            { std::lock_guard<std::mutex> lk(m_); stop_ = true; }
            cv_.notify_one();
            th_.join();
        }
    }
    void run(std::function<void()> fn) {
        if (!th_.joinable()) th_ = std::thread([this] { loop(); });
        {
            std::lock_guard<std::mutex> lk(m_);
            fn_ = std::move(fn);
            done_.store(false, std::memory_order_relaxed);
            has_ = true;
        }
        busy_ = true;
        cv_.notify_one();
    }
    bool joinable() const { return busy_; }
    bool finished() const { return !busy_ || done_.load(std::memory_order_acquire); }
    void join() {
        if (!busy_) return;
        // the caller has nothing else to do: poll rather than sleep, so the job's end is seen at once
        SpinWait spin;
        while (!done_.load(std::memory_order_acquire)) spin();
        busy_ = false;
    }
private:
    void loop() {
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            cv_.wait(lk, [this] { return has_ || stop_; });
            if (!has_) return;
            std::function<void()> fn = std::move(fn_);
            has_ = false;
            lk.unlock();
            fn();
            done_.store(true, std::memory_order_release);
            lk.lock();
        }
    }
    bool busy_ = false;
    bool has_ = false, stop_ = false;
    std::atomic<bool> done_{true};
    std::mutex m_;
    std::condition_variable cv_;
    std::function<void()> fn_;
    std::thread th_;
};

}  // namespace basalt::core

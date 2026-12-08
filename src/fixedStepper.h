#pragma once
#include <algorithm>
#include <chrono>
#include "simParams.h"

// Decides how many fixed-size steps to run each frame so the sim keeps pace
// with real time. When it can't (a step costs more wall time than the dt it
// simulates, e.g. PBF), the sim runs in slow motion at a steady frame rate:
// each frame steps for at most kMaxSimSecsPerFrame instead of always doing
// kMaxStepsPerFrame steps, which is just as slow overall but much choppier.
class FixedStepper {
    using Clock = std::chrono::steady_clock;
    Clock::time_point prev = Clock::now();
    double accumulator = 0.0;   // seconds of real time not yet simulated
    double stepCost = 0.0;      // measured wall seconds per step (smoothed), 0 = not measured yet
    float dt;

public:
    explicit FixedStepper(float dt = kDt) : dt(dt) {}

    // Call right before the first frame, so setup time isn't counted.
    void reset() { prev = Clock::now(); accumulator = 0.0; }

    // Report how long this frame's steps took. Kernel launches are async, so
    // measure up to a point where the GPU has finished (e.g. a readback);
    // otherwise this underestimates and the stepper just allows more steps.
    void stepsTook(int steps, double secs) {
        if (steps <= 0) return;
        double c = secs / steps;
        stepCost = stepCost > 0.0 ? 0.8 * stepCost + 0.2 * c : c;
    }

    int stepsThisFrame() {
        Clock::time_point now = Clock::now();
        accumulator += std::chrono::duration<double>(now - prev).count() * kTimeScale;
        prev = now;

        int maxSteps = kMaxStepsPerFrame;
        if (stepCost > 0.0)
            maxSteps = std::max(1, std::min(maxSteps, (int)(kMaxSimSecsPerFrame / stepCost)));

        int steps = (int)(accumulator / dt);
        if (steps > maxSteps) {
            steps = maxSteps;    // behind real time: drop the backlog
            accumulator = 0.0;
        } else {
            accumulator -= steps * dt;
        }
        return steps;
    }
};

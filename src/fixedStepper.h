#pragma once
#include <algorithm>
#include <chrono>
#include "simParams.h"

// Decides how many fixed-size steps to run each frame so the sim keeps pace
// with real time. When it can't the sim runs in slow motion at a steady frame rate
class FixedStepper {
    using Clock = std::chrono::steady_clock;
    Clock::time_point prev = Clock::now();
    double accumulator = 0.0;   // seconds of real time not yet simulated
    double stepCost = 0.0;      // measured wall seconds per step 
    float dt;

public:
    explicit FixedStepper(float dt = kDt) : dt(dt) {}

    // Call right before the first frame
    void reset() { prev = Clock::now(); accumulator = 0.0; }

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
            steps = maxSteps;    // behind real time and drop the backlog
            accumulator = 0.0;
        } else {
            accumulator -= steps * dt;
        }
        return steps;
    }
};

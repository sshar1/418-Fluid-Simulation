#include <stdio.h>
#include <chrono>
#include <cmath>
#include <vector>

#include "platformgl.h"
#include "benchmark.h"
#include "refRenderer.h"
#include "cudaRenderer.h"
#include "stream.h"

static void readPositions(SPH_sim& sim, GLuint vbo, std::vector<float>& pos) {
    sim.writeToVBO();
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, pos.size() * sizeof(float), pos.data());
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

// Runs skipSteps + 1 untimed steps (the +1 covers one-time costs like CUDA
// JIT), then times `steps` steps. The readback at the end waits for the GPU.
// With profile, a profiler using cudaProfilerApi records only the timed steps.
static double timeSim(SPH_sim& sim, int steps, int skipSteps, float dt, std::vector<float>& pos,
                      bool profile = false) {
    GLuint vbo;
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, vboBytes(sim.getNumParticles()), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    sim.setup(vbo);

    for (int s = 0; s <= skipSteps; s++) sim.step(dt);
    readPositions(sim, vbo, pos);

    if (profile) profilerStart();
    auto start = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; s++) sim.step(dt);
    readPositions(sim, vbo, pos);
    std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
    if (profile) profilerStop();
    return elapsed.count() / steps;
}

int runBenchmark(int n, float boxScale, int steps, float skipSecs, bool usePBF, bool useGS, bool runCPU) {
    if (n <= 0 || boxScale <= 0 || steps <= 0 || skipSecs < 0 || (useGS && !usePBF)) {
        fprintf(stderr, "usage: ./render --bench N BOXSCALE STEPS [pbf [gs]] [--skip SECS] [gpu]\n");
        return 1;
    }
    if (!makeOffscreenContext()) {
        fprintf(stderr, "bench: could not create an EGL OpenGL context\n");
        return 1;
    }

    const float dt = usePBF ? kDtPBF : kDt;
    const int skipSteps = (int)lroundf(skipSecs / dt);
    const char* mode = !usePBF ? "SPH" : useGS ? "PBF-GS" : "PBF-Jacobi";

    std::vector<float> refPos(4 * n), cudaPos(4 * n);
    double refMs = 0;
    if (runCPU) {
        RefRenderer ref(n, kSeed, boxScale, usePBF, useGS);
        refMs = timeSim(ref, steps, skipSteps, dt, refPos);
    }
    CudaRenderer cuda(n, kSeed, boxScale, usePBF, useGS);
    double cudaMs = timeSim(cuda, steps, skipSteps, dt, cudaPos, true);

    float w = kBoundsW * boxScale, h = kBoundsH * boxScale;
    printf("%s n=%d box=%gx%g density=%.1f skip=%gs steps=%d | cuda %.3f ms (%.2fx real time)",
           mode, n, w, h, n / (w * h), skipSecs, steps, cudaMs, 1000.0 * dt / cudaMs);
    if (runCPU) {
        // Only meaningful for small STEPS and no skip: the two sims drift apart over time
        float maxDiff = 0.f;
        for (int i = 0; i < 4 * n; i++) {
            float diff = fabsf(refPos[i] - cudaPos[i]);
            if (diff > maxDiff || std::isnan(diff)) maxDiff = diff;
        }
        printf(", ref %.3f ms, speedup %.1fx, max diff %g", refMs, refMs / cudaMs, maxDiff);
    }
    printf("\n");
    fflush(stdout);   // stdout to a file is only written at a clean exit otherwise
    return 0;
}

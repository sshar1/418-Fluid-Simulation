#include <stdio.h>
#include <chrono>
#include <cmath>
#include <vector>

#include "platformgl.h"
#include "benchmark.h"
#include "refRenderer.h"
#include "cudaRenderer.h"
#include "stream.h"
#include "grid.h"
#include "sphKernels.h"

int gMaxIters = kMaxIters;

// Density error and speed, averaged over the steps measured. C_i = max(rho_i / rho0 - 1, 0)
// is the compression error the PBF solvers use, with rho_i from the same kernel and grid
// as the sims (self included). Speed is the distance moved in one step over dt.
struct Quality {
    double meanC = 0, maxC = 0, meanSpeed = 0, maxSpeed = 0;
    int samples = 0;
};

// pos and prev are float4 per particle, in particle-id order (as read from the VBO)
static void measureQuality(const std::vector<float>& pos, const std::vector<float>& prev, int n,
                           const Grid& grid, float dt, Quality& q) {
    // Counting sort by cell, like the sims' grid build
    std::vector<int> cellStart(grid.numCells() + 1, 0), cell(n);
    for (int i = 0; i < n; i++) {
        cell[i] = grid.cellOf(pos[4 * i], pos[4 * i + 1]);
        cellStart[cell[i] + 1]++;
    }
    for (int c = 0; c < grid.numCells(); c++) cellStart[c + 1] += cellStart[c];
    std::vector<int> next(cellStart.begin(), cellStart.end() - 1);
    std::vector<float> xs(n), ys(n);
    for (int i = 0; i < n; i++) {
        int k = next[cell[i]]++;
        xs[k] = pos[4 * i];
        ys[k] = pos[4 * i + 1];
    }

    double sumC = 0, sumSpeed = 0;
    float maxC = 0, maxSpeed = 0;
    for (int i = 0; i < n; i++) {
        float density = 0;
        grid.forEachNeighbor(xs[i], ys[i], cellStart.data(), [&](int j) {
            float dx = xs[j] - xs[i], dy = ys[j] - ys[i];
            float d2 = dx * dx + dy * dy;
            if (d2 < kH2) density += smoothingKernel(kSmoothingRadius, d2);
        });
        float C = fmaxf(density / kTargetDensity - 1.f, 0.f);
        sumC += C;
        maxC = fmaxf(maxC, C);

        float speed = hypotf(pos[4 * i] - prev[4 * i], pos[4 * i + 1] - prev[4 * i + 1]) / dt;
        sumSpeed += speed;   // a NaN here makes the mean NaN, which flags a blow-up
        maxSpeed = fmaxf(maxSpeed, speed);
    }
    q.meanC += sumC / n;
    q.maxC += maxC;
    q.meanSpeed += sumSpeed / n;
    q.maxSpeed = fmax(q.maxSpeed, maxSpeed);
    q.samples++;
}

static void readPositions(SPH_sim& sim, GLuint vbo, std::vector<float>& pos) {
    sim.writeToVBO();
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, pos.size() * sizeof(float), pos.data());
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

// Runs skipSteps + 1 untimed steps (the +1 covers one-time costs like CUDA
// JIT), then times `steps` steps. The readback at the end waits for the GPU.
// With profile, a profiler using cudaProfilerApi records only the timed steps.
// With q, it then runs `steps` more untimed steps and measures the quality after each.
static double timeSim(SPH_sim& sim, int steps, int skipSteps, float dt, std::vector<float>& pos,
                      bool profile = false, Quality* q = nullptr, float boxScale = 1.f) {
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

    if (q) {
        Grid grid(boxScale);
        std::vector<float> prev = pos;
        for (int s = 0; s < steps; s++) {
            sim.step(dt);
            readPositions(sim, vbo, pos);
            measureQuality(pos, prev, sim.getNumParticles(), grid, dt, *q);
            prev = pos;
        }
    }
    return elapsed.count() / steps;
}

int runBenchmark(int n, float boxScale, int steps, float skipSecs, bool usePBF, bool useGS, bool runCPU,
                 float hz, bool quality) {
    if (n <= 0 || boxScale <= 0 || steps <= 0 || skipSecs < 0 || (useGS && !usePBF) || gMaxIters < 1 || hz < 0) {
        fprintf(stderr, "usage: ./render --bench N BOXSCALE STEPS [pbf [gs]] [--skip SECS] [--iters K] [--hz HZ] [quality] [gpu]\n");
        return 1;
    }
    if (!makeOffscreenContext()) {
        fprintf(stderr, "bench: could not create an EGL OpenGL context\n");
        return 1;
    }

    const float dt = hz > 0 ? 1.f / hz : usePBF ? kDtPBF : kDt;
    const int skipSteps = (int)lroundf(skipSecs / dt);
    const char* mode = !usePBF ? "SPH" : useGS ? "PBF-GS" : "PBF-Jacobi";

    std::vector<float> refPos(4 * n), cudaPos(4 * n);
    double refMs = 0;
    if (runCPU) {
        RefRenderer ref(n, kSeed, boxScale, usePBF, useGS);
        refMs = timeSim(ref, steps, skipSteps, dt, refPos);
    }
    CudaRenderer cuda(n, kSeed, boxScale, usePBF, useGS);
    Quality q;
    double cudaMs = timeSim(cuda, steps, skipSteps, dt, cudaPos, true, quality ? &q : nullptr, boxScale);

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
    if (quality)
        printf(" | quality: dt=1/%g iters=%d mean C %.4f, max C %.4f, mean speed %.3f, max speed %.2f",
               1.f / dt, usePBF ? gMaxIters : 0, q.meanC / q.samples, q.maxC / q.samples,
               q.meanSpeed / q.samples, q.maxSpeed);
    printf("\n");
    fflush(stdout);   // stdout to a file is only written at a clean exit otherwise
    return 0;
}

#include <algorithm>
#include <cmath>
#include "platformgl.h"
#include "refRenderer.h"
#include "simParams.h"
#include "colormap.h"
#include "sphKernels.h"

// Serial CPU version of CudaRenderer

using Float4 = RefRenderer::Float4;

static inline Float4 operator+(Float4 a, Float4 b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
static inline Float4 operator-(Float4 a, Float4 b) { return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; }
static inline Float4 operator*(Float4 a, float s)  { return {a.x * s, a.y * s, a.z * s, a.w * s}; }
static inline Float4 operator*(float s, Float4 a)  { return a * s; }
static inline Float4 operator/(Float4 a, float s)  { return {a.x / s, a.y / s, a.z / s, a.w / s}; }
static inline Float4& operator+=(Float4& a, Float4 b) { a = a + b; return a; }
static inline float dot(Float4 a, Float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

static inline Float4 overlapDir(int i, int j) {
    unsigned a = std::min(i, j), b = std::max(i, j);
    float ang = ((a * 73856093u ^ b * 19349663u) % 6283u) * 0.001f;
    float s = i < j ? 1.f : -1.f;
    return {s * cosf(ang), s * sinf(ang), 0.f, 0.f};
}

// Same as the CUDA kernels: false for self and for neighbors outside h (no gradient)
static inline bool pbfDir(int i, int j, Float4 d, float& dst, Float4& dir) {
    float dst2 = dot(d, d);
    if (dst2 >= kH2) return false;
    if (dst2 <= __FLT_EPSILON__) {
        if (j == i) return false;
        dst = 0.f; dir = overlapDir(i, j);
    } else {
        dst = sqrtf(dst2); dir = d * (1.f / dst);
    }
    return true;
}

RefRenderer::RefRenderer(int numParticles, unsigned int seed, float boxScale, bool usePBF, bool useGS)
    : SPH_sim(seed, boxScale), n(numParticles), vbo(0), usePBF(usePBF), useGS(useGS),
      pos(numParticles), vel(numParticles), pred(numParticles),
      posTmp(numParticles), velTmp(numParticles), predTmp(numParticles),
      densities(numParticles), nearDensities(numParticles), lambdas(numParticles),
      cellStart(grid.numCells() + 1), rank(numParticles), colors(4 * numParticles) {}

void RefRenderer::setup(unsigned int v) {
    vbo = v;
    spawnParticles(n, (float*)pos.data(), (float*)vel.data());
}

RefRenderer::Float4 RefRenderer::clampToBox(Float4 p) const {
    const float hx = grid.boundsW / 2 - kParticleRadius, hy = grid.boundsH / 2 - kParticleRadius;
    p.x = fminf(fmaxf(p.x, -hx), hx);
    p.y = fminf(fmaxf(p.y, -hy), hy);
    return p;
}

// Predict where particle will be in a bit from now after applying gravity
void RefRenderer::predict(float dt, float lookahead) {
    for (int i = 0; i < n; i++) {
        vel[i].y += kGravity * dt;
        pred[i] = {pos[i].x + vel[i].x * lookahead, pos[i].y + vel[i].y * lookahead, 0.f, 0.f};
    }
}

// Does a count, scan, and reorder like the cuda version
void RefRenderer::buildGrid() {
    std::fill(cellStart.begin(), cellStart.end(), 0);
    for (int i = 0; i < n; i++)
        rank[i] = cellStart[grid.cellOf(pred[i].x, pred[i].y)]++;

    int sum = 0;
    for (int& c : cellStart) { int count = c; c = sum; sum += count; }

    for (int i = 0; i < n; i++) {
        int dst = cellStart[grid.cellOf(pred[i].x, pred[i].y)] + rank[i];
        posTmp[dst] = pos[i];
        velTmp[dst] = vel[i];
        predTmp[dst] = pred[i];
    }
    pos.swap(posTmp);
    vel.swap(velTmp);
    pred.swap(predTmp);
}

void RefRenderer::applyViscosity(const std::vector<Float4>& at, float dt) {
    for (int i = 0; i < n; i++) {
        const Float4 p = at[i], v = vel[i];
        float vx = 0.f, vy = 0.f, vz = 0.f;
        grid.forEachNeighbor(p.x, p.y, cellStart.data(), [&](int j) {
            Float4 d = at[j] - p;
            float dst2 = dot(d, d);
            if (dst2 >= kH2) return;   // outside h: adds nothing
            float influence = viscositySmoothingKernel(kSmoothingRadius, dst2);
            vx += (vel[j].x - v.x) * influence;
            vy += (vel[j].y - v.y) * influence;
            vz += (vel[j].z - v.z) * influence;
        });
        Float4 out = v;   // keeps w (particle id)
        out.x += vx * kViscosityStrength * dt;
        out.y += vy * kViscosityStrength * dt;
        out.z += vz * kViscosityStrength * dt;
        velTmp[i] = out;
    }
    vel.swap(velTmp);
}

void RefRenderer::step(float dt) {
    if (usePBF) stepPBF(dt);
    else        stepSPH(dt);
}

void RefRenderer::stepSPH(float dt) {
    predict(dt, kPredictLookahead);
    buildGrid();
    const int* cs = cellStart.data();

    // Densities
    for (int i = 0; i < n; i++) {
        const Float4 p = pred[i];
        float density = 0.f, nearDensity = 0.f;
        grid.forEachNeighbor(p.x, p.y, cs, [&](int j) {
            Float4 d = pred[j] - p;
            float dst2 = dot(d, d);
            if (dst2 >= kH2) return;   // outside h: adds nothing
            density     += smoothingKernel(kSmoothingRadius, dst2);
            nearDensity += nearDensityKernel(kSmoothingRadius, dst2);
        });
        densities[i] = density;
        nearDensities[i] = nearDensity;
    }

    // Pressures
    for (int i = 0; i < n; i++) {
        const Float4 p = pred[i];
        Float4 pressure = {0.f, 0.f, 0.f, 0.f};
        grid.forEachNeighbor(p.x, p.y, cs, [&](int j) {
            if (j == i) return;

            Float4 d = pred[j] - p;
            float dst2 = dot(d, d);
            if (dst2 >= kH2) return;   // outside h: both kernel derivatives are 0
            float dst; Float4 dir;
            if (dst2 > 0.f) { dst = sqrtf(dst2); dir = d * (1.f / dst); }
            else            { dst = 0.f; dir = overlapDir(i, j); }

            float sharedPressure = calculateSharedPressure(densities[i], densities[j]);
            float sharedNearPressure = calculateSharedNearPressure(nearDensities[i], nearDensities[j]);
            float scale = sharedPressure * smoothingKernelDerivative(kSmoothingRadius, dst) / densities[j]
                        + sharedNearPressure * nearDensityKernelDerivative(kSmoothingRadius, dst) / nearDensities[j];
            pressure += dir * scale;
        });
        Float4 pressureAccel = pressure / densities[i];
        vel[i] += pressureAccel * dt;
    }

    applyViscosity(pred, dt);

    // kernelStep equivalent
    const float hx = grid.boundsW / 2 - kParticleRadius, hy = grid.boundsH / 2 - kParticleRadius;
    for (int i = 0; i < n; i++) {
        Float4& p = pos[i]; Float4& v = vel[i];
        p.x += v.x * dt;
        p.y += v.y * dt;
        if (fabsf(p.x) > hx) { p.x = copysignf(hx, p.x); v.x *= -kCollisionDamping; }
        if (fabsf(p.y) > hy) { p.y = copysignf(hy, p.y); v.y *= -kCollisionDamping; }
    }
}

float RefRenderer::jacobiIteration() {
    const int* cs = cellStart.data();
    float maxErr = 0.f;

    // kernelLambda
    for (int i = 0; i < n; i++) {
        const Float4 p = pred[i];
        float density = 0.f, sumGradSq = 0.f;
        Float4 gradI = {0.f, 0.f, 0.f, 0.f};
        grid.forEachNeighbor(p.x, p.y, cs, [&](int j) {
            Float4 d = pred[j] - p;
            float dst2 = dot(d, d);
            if (dst2 >= kH2) return;   // outside h: adds no density and no gradient
            density += smoothingKernel(kSmoothingRadius, dst2);

            float dst; Float4 dir;
            if (!pbfDir(i, j, d, dst, dir)) return;
            Float4 g = dir * (-smoothingKernelDerivative(kSmoothingRadius, dst) / kTargetDensity);
            gradI += g;
            sumGradSq += dot(g, g);
        });

        float C = fmaxf(density / kTargetDensity - 1.f, 0.f);
        lambdas[i] = -C / (dot(gradI, gradI) + sumGradSq + kPBFRelaxationJacobi);
        densities[i] = density;
        maxErr = fmaxf(maxErr, C);
    }

    // kernelDeltaX
    for (int i = 0; i < n; i++) {
        const Float4 p = pred[i];
        Float4 delta = {0.f, 0.f, 0.f, 0.f};
        grid.forEachNeighbor(p.x, p.y, cs, [&](int j) {
            float dst; Float4 dir;
            if (!pbfDir(i, j, pred[j] - p, dst, dir)) return;
            Float4 gradW = -smoothingKernelDerivative(kSmoothingRadius, dst) * dir;
            delta += (lambdas[i] + lambdas[j]) * gradW;
        });
        Float4 q = clampToBox(p + delta / kTargetDensity);
        q.z = 0.f;
        q.w = 0.f;
        predTmp[i] = q;
    }
    pred.swap(predTmp);
    return maxErr;
}

// Gauss-Seidel iteration also uses coloring so we get similar results
float RefRenderer::gaussSeidelIteration() {
    float maxErr = 0.f;
    for (int color = 0; color < 9; color++) {
        int ox = color % 3, oy = color / 3;
        for (int cy = oy; cy < grid.rows; cy += 3)
            for (int cx = ox; cx < grid.cols; cx += 3)
                gaussSeidelCell(cx, cy, maxErr);
    }
    return maxErr;
}

void RefRenderer::gaussSeidelCell(int cx, int cy, float& maxErr) {
    const int* cs = cellStart.data();
    int x0 = Grid::clampCell(cx - 1, grid.cols), x1 = Grid::clampCell(cx + 1, grid.cols);
    int y0 = std::max(cy - 1, 0), y1 = std::min(cy + 1, grid.rows - 1);
    auto forEachCandidate = [&](auto f) {
        for (int row = y0; row <= y1; row++) {
            int end = cs[row * grid.cols + x1 + 1];
            for (int j = cs[row * grid.cols + x0]; j < end; j++) f(j);
        }
    };

    int cell = cy * grid.cols + cx;
    for (int i = cs[cell]; i < cs[cell + 1]; i++) {
        const Float4 p = pred[i];
        auto gradOf = [&](int j, Float4& g) {
            float dst; Float4 dir;
            if (!pbfDir(i, j, pred[j] - p, dst, dir)) return false;
            g = dir * (-smoothingKernelDerivative(kSmoothingRadius, dst) / kTargetDensity);
            return true;
        };

        float density = 0.f, sumGradSq = 0.f;
        Float4 gradI = {0.f, 0.f, 0.f, 0.f};
        forEachCandidate([&](int j) {
            Float4 d = pred[j] - p;
            float dst2 = dot(d, d);
            if (dst2 >= kH2) return;   // outside h: adds no density and no gradient
            density += smoothingKernel(kSmoothingRadius, dst2);
            Float4 g;
            if (!gradOf(j, g)) return;
            gradI += g;
            sumGradSq += dot(g, g);
        });

        float C = fmaxf(density / kTargetDensity - 1.f, 0.f);
        densities[i] = density;
        maxErr = fmaxf(maxErr, C);
        if (C == 0.f) {
            pred[i] = clampToBox(p);
            continue;
        }
        float lambda = -C / (dot(gradI, gradI) + sumGradSq + kPBFRelaxationGS);

        forEachCandidate([&](int j) {
            Float4 g;
            if (!gradOf(j, g)) return;
            pred[j] = clampToBox(pred[j] - lambda * g);
        });
        pred[i] = clampToBox(p + lambda * gradI);
    }
}

void RefRenderer::stepPBF(float dt) {
    predict(dt, dt);
    buildGrid();

    for (int it = 0; it < gMaxIters; it++) {
        float maxErr = useGS ? gaussSeidelIteration() : jacobiIteration();
        if (maxErr < kMaxDensityError) break;
    }

    // kernelUpdateVelocity equivlent
    for (int i = 0; i < n; i++) {
        vel[i].x = (pred[i].x - pos[i].x) / dt;
        vel[i].y = (pred[i].y - pos[i].y) / dt;
        vel[i].z = (pred[i].z - pos[i].z) / dt;
        pos[i] = {pred[i].x, pred[i].y, pred[i].z, 1.f};
    }

    applyViscosity(pos, dt);
}

void RefRenderer::writeToVBO() {
    for (int i = 0; i < n; i++) {
        int id = (int)vel[i].w;
        posTmp[id] = pos[i];
        RGBA8 c = speedToColor(vel[i].x, vel[i].y);
        unsigned char* out = &colors[4 * id];
        out[0] = c.r; out[1] = c.g; out[2] = c.b; out[3] = c.a;
    }

    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferSubData(GL_ARRAY_BUFFER, 0, posTmp.size() * sizeof(Float4), posTmp.data());
    glBufferSubData(GL_ARRAY_BUFFER, vboColorOffset(n), colors.size(), colors.data());
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

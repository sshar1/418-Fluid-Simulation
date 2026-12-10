#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <utility>
#include <vector>
#include <math_constants.h>

#include "platformgl.h"          // must come before cuda_gl_interop.h
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <cuda_profiler_api.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

#include "cudaRenderer.h"
#include "simParams.h"
#include "sphKernels.h"
#include "colormap.h"
#include "helper_math.h"

void profilerStart() { cudaProfilerStart(); }
void profilerStop()  { cudaProfilerStop(); }

// Wrap CUDA API calls: print the error and exit instead of silently continuing.
#define cudaCheck(call) \
    do { \
        cudaError_t err_ = (call); \
        if (err_ != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err_)); \
            exit(1); \
        } \
    } while (0)

////////////////////////////////////////////////////////////////////////////////////////

CudaRenderer::CudaRenderer(int numParticles, unsigned int seed, float boxScale, bool usePBF, bool useGS)
    : SPH_sim(seed, boxScale), numParticles(numParticles),
      positions(nullptr), velocities(nullptr), densities(nullptr), nearDensities(nullptr), predictedPos(nullptr),
      posTmp(nullptr), velTmp(nullptr), predPosTmp(nullptr), lambdas(nullptr), dMaxErr(nullptr), cellStart(nullptr), rank(nullptr), vboResource(nullptr), usePBF(usePBF), useGS(useGS) {}

CudaRenderer::~CudaRenderer() {
    if (vboResource) cudaGraphicsUnregisterResource(vboResource);
    cudaFree(positions);
    cudaFree(velocities);
    cudaFree(densities);
    cudaFree(nearDensities);
    cudaFree(predictedPos);
    cudaFree(posTmp);
    cudaFree(velTmp);
    cudaFree(predPosTmp);
    cudaFree(lambdas);
    cudaFree(dMaxErr);
    cudaFree(cellStart);
    cudaFree(rank);
}

void CudaRenderer::setup(unsigned int vbo) {
    int deviceCount = 0;
    bool isFastGPU = false;
    std::string name;
    cudaCheck(cudaGetDeviceCount(&deviceCount));

    printf("---------------------------------------------------------\n");
    printf("Initializing CUDA for CudaRenderer\n");
    printf("Found %d CUDA devices\n", deviceCount);

    for (int i=0; i<deviceCount; i++) {
        cudaDeviceProp deviceProps;
        cudaGetDeviceProperties(&deviceProps, i);
        name = deviceProps.name;
        if (name.compare("NVIDIA GeForce RTX 2080") == 0)
        {
            isFastGPU = true;
        }

        printf("Device %d: %s\n", i, deviceProps.name);
        printf("   SMs:        %d\n", deviceProps.multiProcessorCount);
        printf("   Global mem: %.0f MB\n", static_cast<float>(deviceProps.totalGlobalMem) / (1024 * 1024));
        printf("   CUDA Cap:   %d.%d\n", deviceProps.major, deviceProps.minor);
    }
    printf("---------------------------------------------------------\n");
    if (!isFastGPU)
    {
        printf("WARNING: "
               "You're not running on a fast GPU, please consider using "
               "NVIDIA RTX 2080.\n");
        printf("---------------------------------------------------------\n");
    }

    // Initial state is built on the host by SPH_sim (same code and RNG as the
    // ref sim), then copied to the GPU.
    std::vector<float4> pos(numParticles), vel(numParticles);
    spawnParticles(numParticles, (float*)pos.data(), (float*)vel.data());

    cudaCheck(cudaMalloc(&positions, numParticles * sizeof(float4)));
    cudaCheck(cudaMalloc(&velocities, numParticles * sizeof(float4)));
    cudaCheck(cudaMalloc(&densities, numParticles * sizeof(float)));
    cudaCheck(cudaMalloc(&nearDensities, numParticles * sizeof(float)));
    cudaCheck(cudaMalloc(&predictedPos, numParticles * sizeof(float4)));
    cudaCheck(cudaMalloc(&posTmp, numParticles * sizeof(float4)));
    cudaCheck(cudaMalloc(&velTmp, numParticles * sizeof(float4)));
    cudaCheck(cudaMalloc(&predPosTmp, numParticles * sizeof(float4)));
    cudaCheck(cudaMalloc(&lambdas, numParticles * sizeof(float)));
    cudaCheck(cudaMalloc(&dMaxErr, sizeof(float)));
    cudaCheck(cudaMalloc(&cellStart, (grid.numCells() + 1) * sizeof(int)));
    cudaCheck(cudaMalloc(&rank, numParticles * sizeof(int)));
    cudaCheck(cudaMemcpy(positions, pos.data(), numParticles * sizeof(float4), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(velocities, vel.data(), numParticles * sizeof(float4), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemset(densities, 0, numParticles * sizeof(float)));
    cudaCheck(cudaMemset(nearDensities, 0, numParticles * sizeof(float)));

    cudaCheck(cudaGraphicsGLRegisterBuffer(&vboResource, vbo, cudaGraphicsMapFlagsWriteDiscard));
}

// Returns (density, near density), both from one pass over the neighbors
__device__ float2 calculateDensity(const float4* positions, float4 pos, Grid grid, const int* cellStart) {
    float density = 0.f, nearDensity = 0.f;
    grid.forEachNeighbor(pos.x, pos.y, cellStart, [&](int particle) {
        float4 d = positions[particle] - pos;
        float dst2 = dot(d, d);
        if (dst2 >= kH2) return;   // outside h: adds nothing
        density     += smoothingKernel(kSmoothingRadius, dst2);
        nearDensity += nearDensityKernel(kSmoothingRadius, dst2);
    });

    return make_float2(density, nearDensity);
}

__device__ float3 calculateViscosityForce(const float4* positions, const float4* velocities, int particleIndex, Grid grid, const int* cellStart) {
    float3 viscosity = make_float3(0.f, 0.f, 0.f);
    const float4 pos = positions[particleIndex];
    const float4 vel = velocities[particleIndex];
    grid.forEachNeighbor(pos.x, pos.y, cellStart, [&](int particle) {
        float4 d = positions[particle] - pos;
        float dst2 = dot(d, d);
        if (dst2 >= kH2) return;   // outside h: adds nothing, so skip loading its velocity
        float influence = viscositySmoothingKernel(kSmoothingRadius, dst2);
        float4 vj = velocities[particle];
        viscosity += make_float3(vj.x - vel.x, vj.y - vel.y, vj.z - vel.z) * influence;
    });

    return viscosity * kViscosityStrength;
}

// A = summation {A_j / p_j * ∇W} = summation {∇W}
// __device__ float3 calculateDensityGradient(const float4* positions, float4 pos, float* densities, int n) {
//     float4 grad = make_float4(0.f, 0.f, 0.f, 0.f);
//     for (int particle = 0; particle < n; particle++) {
//         float4 d = positions[particle] - pos;

//         float dst_squared = dot(d, d);
//         if (dst_squared <= __FLT_EPSILON__) continue;

//         float dst = sqrt(dst_squared);
//         float4 dir = d / dst;

//         grad += -dir * smoothingKernelDerivative(kSmoothingRadius, dst);
//     }

//     float3 res = make_float3(grad.x, grad.y, grad.z);
//     return res; 
// }

// Direction to push apart two particles at the same spot (i, j are indices).
__device__ inline float4 overlapDir(int i, int j) {
    unsigned a = min(i, j), b = max(i, j);
    float ang = ((a * 73856093u ^ b * 19349663u) % 6283u) * 0.001f;
    float s = i < j ? 1.f : -1.f;
    return make_float4(s * cosf(ang), s * sinf(ang), 0.f, 0.f);
}

// A = summation {A_j / p_j * ∇W} = summation {∇W}
__device__ float4 calculatePressureForce(const float4* positions, float4 pos, const float* densities, const float* nearDensities,
                                         int particle, Grid grid, const int* cellStart) {
    float4 pressure = make_float4(0.f, 0.f, 0.f, 0.f);
    float myDensity = densities[particle];
    float myNearDensity = nearDensities[particle];
    grid.forEachNeighbor(pos.x, pos.y, cellStart, [&](int i) {
        if (i == particle) return;

        float4 d = positions[i] - pos;
        float dst_squared = dot(d, d);
        if (dst_squared >= kH2) return;   // outside h: both kernel derivatives are 0

        // One division for the direction, instead of one per float4 component
        float dst; float4 dir;
        if (dst_squared > 0.f) { dst = sqrtf(dst_squared); dir = d * (1.f / dst); }
        else                   { dst = 0.f; dir = overlapDir(particle, i); }  // exact overlap: push apart anyway

        float densityNeighbor = densities[i];
        float sharedPressure = calculateSharedPressure(myDensity, densityNeighbor);

        // Near pressure which is alwasy repulsive
        float nearDensityNeighbor = nearDensities[i];
        float sharedNearPressure = calculateSharedNearPressure(myNearDensity, nearDensityNeighbor);

        // Combine the scalars first, then scale the direction once
        float scale = sharedPressure * smoothingKernelDerivative(kSmoothingRadius, dst) / densityNeighbor
                    + sharedNearPressure * nearDensityKernelDerivative(kSmoothingRadius, dst) / nearDensityNeighbor;
        pressure += dir * scale;
    });

    // float3 res = make_float3(pressure.x, pressure.y, pressure.z);
    // return res; 
    return pressure;
}

__global__ void kernelDensities(const float4* pos, float* densities, float* nearDensities, Grid grid, const int* cellStart, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float2 d = calculateDensity(pos, pos[i], grid, cellStart);
    densities[i] = d.x;
    nearDensities[i] = d.y;
}

__global__ void kernelPressures(float4* pos, float4* vel, const float* densities, const float* nearDensities,
                                Grid grid, const int* cellStart, int n, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float4 p = pos[i];

    // Apply pressure forces
    float4 pressureForce = calculatePressureForce(pos, p, densities, nearDensities, i, grid, cellStart);
    float4 pressureAccel = pressureForce / densities[i];
    vel[i] += pressureAccel * dt;
}

// Reads every neighbor's velocity, so it writes to a separate buffer (velOut):
// updating vel in place would let threads read a mix of old and new velocities.
__global__ void kernelViscosity(const float4* pos, const float4* vel, float4* velOut, Grid grid, const int* cellStart, int n, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // Like Sebastian's: no division by density, the strength absorbs it
    float3 viscosityAccel = calculateViscosityForce(pos, vel, i, grid, cellStart);
    float4 v = vel[i];   // keeps w (particle id)
    v.x += viscosityAccel.x * dt;
    v.y += viscosityAccel.y * dt;
    v.z += viscosityAccel.z * dt;
    velOut[i] = v;
}

__global__ void kernelStep(float4* pos, float4* vel, float* densities, Grid grid, int n, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float4 p = pos[i];
    float4 v = vel[i];

    // v.y += kGravity * dt;
    p.x += v.x * dt;
    p.y += v.y * dt;

    // bounce off the box walls: clamp inside and reflect with damping
    const float hx = grid.boundsW / 2 - kParticleRadius, hy = grid.boundsH / 2 - kParticleRadius;
    if (fabsf(p.x) > hx) { p.x = copysignf(hx, p.x); v.x *= -kCollisionDamping; }
    if (fabsf(p.y) > hy) { p.y = copysignf(hy, p.y); v.y *= -kCollisionDamping; }

    pos[i] = p;
    vel[i] = v;
}

// Apply gravity, then predict where each particle will be lookahead seconds from now.
__global__ void kernelPredict(const float4* pos, float4* vel, float4* pred, int n, float dt, float lookahead) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float4 p = pos[i];
    float4 v = vel[i];
    v.y += kGravity * dt;
    vel[i] = v;
    pred[i] = make_float4(p.x + v.x * lookahead, p.y + v.y * lookahead, 0.f, 0.f);
}

__global__ void kernelCount(const float4* pos, int* cellStart, int* rank, Grid grid, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    rank[i] = atomicAdd(&cellStart[grid.cellOf(pos[i].x, pos[i].y)], 1);
}

__global__ void kernelReorder(const float4* pos, const float4* vel, const float4* pred,
                              float4* posTmp, float4* velTmp, float4* predPosTmp,
                              const int* cellStart, const int* rank, Grid grid, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int dst = cellStart[grid.cellOf(pred[i].x, pred[i].y)] + rank[i];
    posTmp[dst] = pos[i];
    velTmp[dst] = vel[i];
    predPosTmp[dst] = pred[i];
}

void CudaRenderer::buildGrid() {
    int threads = kBlockSize;
    int blocks  = (numParticles + threads - 1) / threads;
    int cells   = grid.numCells() + 1;
    cudaCheck(cudaMemset(cellStart, 0, cells * sizeof(int)));
    kernelCount<<<blocks, threads>>>((float4*)predictedPos, cellStart, rank, grid, numParticles);
    thrust::exclusive_scan(thrust::device, cellStart, cellStart + cells, cellStart);
    kernelReorder<<<blocks, threads>>>((float4*)positions, (float4*)velocities, (float4*)predictedPos, (float4*)posTmp, (float4*)velTmp,
                                       (float4*)predPosTmp, cellStart, rank, grid, numParticles);
    std::swap(positions, posTmp);
    std::swap(velocities, velTmp);
    std::swap(predictedPos, predPosTmp);
}

void CudaRenderer::step(float dt) {
    if (usePBF) { stepPBF(dt); return; }

    int threads = kBlockSize;
    int blocks  = (numParticles + threads - 1) / threads;
    kernelPredict<<<blocks, threads>>>((float4*)positions, (float4*)velocities, (float4*)predictedPos, numParticles, dt, kPredictLookahead);
    buildGrid(); // TODO may be appropriate to only build grid once per display step than sim step, or only build once every k*dt seconds

    kernelDensities<<<blocks, threads>>>((float4*)predictedPos, densities, nearDensities, grid, cellStart, numParticles);
    kernelPressures<<<blocks, threads>>>((float4*)predictedPos, (float4*)velocities, densities, nearDensities, grid, cellStart, numParticles, dt);
    kernelViscosity<<<blocks, threads>>>((float4*)predictedPos, (float4*)velocities, (float4*)velTmp, grid, cellStart, numParticles, dt);
    std::swap(velocities, velTmp);
    kernelStep<<<blocks, threads>>>((float4*)positions, (float4*)velocities, densities, grid, numParticles, dt);
    cudaCheck(cudaGetLastError());
}

__global__ void kernelLambda(const float4* pos, float* lambdas, float* densities, float* maxErr,
                             Grid grid, const int* cellStart, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const float4 p = pos[i];
    float density = 0.f;
    float4 gradI = make_float4(0.f, 0.f, 0.f, 0.f);
    float sumGradSq = 0.f;
    grid.forEachNeighbor(p.x, p.y, cellStart, [&](int j) {
        // Calculate density
        float4 d = pos[j] - p;
        float dst2 = dot(d, d);
        if (dst2 >= kH2) return;   // outside h: adds no density and no gradient
        density += smoothingKernel(kSmoothingRadius, dst2);

        float dst; float4 dir;
        if (dst2 <= __FLT_EPSILON__) {
            if (j == i) return; // No gradient at self
            dst = 0.f; dir = overlapDir(i, j);  // exact overlap: push apart anyway
        } else {
            dst = sqrtf(dst2); dir = d * (1.f / dst);
        }
        float4 g = dir * (-smoothingKernelDerivative(kSmoothingRadius, dst) / kTargetDensity);
        gradI += g;
        sumGradSq += dot(g, g);
    });

    float C = fmaxf(density / kTargetDensity - 1.f, 0.f);
    lambdas[i] = -C / (dot(gradI, gradI) + sumGradSq + kPBFRelaxationJacobi);
    densities[i] = density;

    atomicMax((int*)maxErr, __float_as_int(C));
}

__global__ void kernelDeltaX(const float4* pos, const float* lambdas, float4* predOut,
                             Grid grid, const int* cellStart, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const float4 p = pos[i];
    const float lambdaI = lambdas[i];
    float4 delta = make_float4(0.f, 0.f, 0.f, 0.f);
    grid.forEachNeighbor(p.x, p.y, cellStart, [&](int j) {
        float4 d = pos[j] - p;
        float dst2 = dot(d, d);
        if (dst2 >= kH2) return;   // outside h: no gradient, so skip loading its lambda

        float dst; float4 dir;
        if (dst2 <= __FLT_EPSILON__) {
            if (j == i) return;                 // self: no gradient
            dst = 0.f; dir = overlapDir(i, j);  // exact overlap: push apart anyway
        } else {
            dst = sqrtf(dst2); dir = d * (1.f / dst);
        }
        float4 gradW = -smoothingKernelDerivative(kSmoothingRadius, dst) * dir;
        delta += (lambdaI + lambdas[j]) * gradW;
    });

    float4 q = p + delta / kTargetDensity;

    // Clamp within box boundaries
    const float hx = grid.boundsW / 2 - kParticleRadius, hy = grid.boundsH / 2 - kParticleRadius;
    q.x = fminf(fmaxf(q.x, -hx), hx);
    q.y = fminf(fmaxf(q.y, -hy), hy);
    q.z = 0.f; // TODO fix when we go into 3d
    q.w = 0.f;

    predOut[i] = q;
}

__global__ void kernelGSColor(float4* pos, float* densities, float* maxErr,
                              Grid grid, const int* cellStart, int color) {
    // Offset of this color
    // 6 7 8
    // 3 4 5
    // 0 1 2
    int ox = color % 3;
    int oy = color / 3;

    // How many cells contain this color
    int cellsX = (grid.cols - ox + 2) / 3;
    int cellsY = (grid.rows - oy + 2) / 3;

    // warp number
    int t = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (t >= cellsX * cellsY) return;

    // This warp's specific cell
    int cx = (t % cellsX) * 3 + ox;
    int cy = (t / cellsX) * 3 + oy;
    int cell = cy * grid.cols + cx;
    const float hx = grid.boundsW / 2 - kParticleRadius, hy = grid.boundsH / 2 - kParticleRadius;

    // segStart[r] is where row r's particles begin and segLen[r] is how many there are
    int segStart[3], segLen[3];
    for (int r = 0; r < 3; r++) {
        int row = cy - 1 + r;
        if (row < 0 || row >= grid.rows) { 
            segStart[r] = segLen[r] = 0; 
            continue; 
        }
        int x0 = Grid::clampCell(cx - 1, grid.cols);
        int x1 = Grid::clampCell(cx + 1, grid.cols);
        segStart[r] = cellStart[row * grid.cols + x0];
        segLen[r] = cellStart[row * grid.cols + x1 + 1] - segStart[r];
    }
    int total = segLen[0] + segLen[1] + segLen[2];

    auto forMyNeighbors = [&](auto f) {
        for (int k = lane; k < total; k += 32)
            f(k < segLen[0] ? segStart[0] + k
              : k < segLen[0] + segLen[1] ? segStart[1] + k - segLen[0]
              : segStart[2] + k - segLen[0] - segLen[1]);
    };

    // All threads work on the same particle at once
    for (int i = cellStart[cell]; i < cellStart[cell + 1]; i++) {
        const float4 p = pos[i];
        auto gradOf = [&](int j, float4& g) {
            float4 d = pos[j] - p;
            float dst2 = dot(d, d);
            if (dst2 >= kH2) return false;   // outside h: no gradient (and no write to it)
            float dst; float4 dir;
            if (dst2 <= __FLT_EPSILON__) {
                if (j == i) return false;
                dst = 0.f; dir = overlapDir(i, j);
            } else {
                dst = sqrtf(dst2); dir = d * (1.f / dst);
            }
            g = dir * (-smoothingKernelDerivative(kSmoothingRadius, dst) / kTargetDensity);
            return true;
        };

        // Get density and gradI and sumGradSq, like jacobi
        float density = 0.f, sumGradSq = 0.f;
        float4 gradI = make_float4(0.f, 0.f, 0.f, 0.f);
        forMyNeighbors([&](int j) {
            float4 d = pos[j] - p;
            float dst2 = dot(d, d);
            if (dst2 >= kH2) return;   // outside h: adds no density and no gradient
            density += smoothingKernel(kSmoothingRadius, dst2);
            float4 g;
            if (!gradOf(j, g)) return;
            gradI += g;
            sumGradSq += dot(g, g);
        });

        // Butterfly all-reduce across the warp
        for (int off = 16; off > 0; off /= 2) {
            density   += __shfl_xor_sync(0xffffffff, density, off);
            sumGradSq += __shfl_xor_sync(0xffffffff, sumGradSq, off);
            gradI.x   += __shfl_xor_sync(0xffffffff, gradI.x, off);
            gradI.y   += __shfl_xor_sync(0xffffffff, gradI.y, off);
            gradI.z   += __shfl_xor_sync(0xffffffff, gradI.z, off);
        }

        float C = fmaxf(density / kTargetDensity - 1.f, 0.f);
        if (lane == 0) {
            densities[i] = density;
            atomicMax((int*)maxErr, __float_as_int(C));
        }
        // if (C == 0.f) continue;
        if (C == 0.f) {   // nothing pushes it, but it must stay in the box
            if (lane == 0) { float4 q = p; q.x = fminf(fmaxf(q.x, -hx), hx); q.y = fminf(fmaxf(q.y, -hy), hy); pos[i] = q; }
            __syncwarp();
            continue;
        }
        float lambda = -C / (dot(gradI, gradI) + sumGradSq + kPBFRelaxationGS);

        // Set position of all neighbors first
        forMyNeighbors([&](int j) {
            float4 g;
            if (!gradOf(j, g)) return;
            float4 q = pos[j] - lambda * g;
            q.x = fminf(fmaxf(q.x, -hx), hx);
            q.y = fminf(fmaxf(q.y, -hy), hy);
            pos[j] = q;
        });
        __syncwarp();

        // Now set my position
        if (lane == 0) {
            float4 q = p + lambda * gradI;
            q.x = fminf(fmaxf(q.x, -hx), hx);
            q.y = fminf(fmaxf(q.y, -hy), hy);
            pos[i] = q;
        }
        __syncwarp();
    }
}

// For PBF
__global__ void kernelUpdateVelocity(float4* pos, const float4* pred, float4* vel, int n, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float4 p = pos[i];
    float4 q = pred[i];
    float4 v = vel[i];
    v.x = (q.x - p.x) / dt;
    v.y = (q.y - p.y) / dt;
    v.z = (q.z - p.z) / dt;
    // TODO for now v.w is holding the id, but won't once we switch to 3d

    vel[i] = v;
    pos[i] = make_float4(q.x, q.y, q.z, 1.f);
}

void CudaRenderer::stepPBF(float dt) {
    int threads = kBlockSize;
    int blocks  = (numParticles + threads - 1) / threads;
    kernelPredict<<<blocks, threads>>>((float4*)positions, (float4*)velocities, (float4*)predictedPos, numParticles, dt, dt);
    buildGrid(); // TODO may be appropriate to only build grid once per display step than sim step, or only build once every k*dt seconds

    for (int it = 0; it < kMaxIters; it++) {
        cudaMemset(dMaxErr, 0, sizeof(float));
        if (useGS) {
            for (int color = 0; color < 9; color++) {
                int color_cols = ((grid.cols - color % 3 + 2) / 3);
                int color_rows = ((grid.rows - color / 3 + 2) / 3);
                int cells = color_cols * color_rows; // Number of cells with this color; aka number of warps to launch

                // One warp per cell, 32 threads work on same particle, but each works on a different neighbor 
                kernelGSColor<<<(cells * 32 + kGSBlockSize - 1) / kGSBlockSize, kGSBlockSize>>>((float4*)predictedPos, densities, dMaxErr, grid, cellStart, color);
            }
        } else {
            kernelLambda<<<blocks, threads>>>((float4*)predictedPos, lambdas, densities, dMaxErr, grid, cellStart, numParticles);
            kernelDeltaX<<<blocks, threads>>>((float4*)predictedPos, lambdas, (float4*)predPosTmp, grid, cellStart, numParticles);
            std::swap(predictedPos, predPosTmp);
        }

        float maxErr;
        cudaMemcpy(&maxErr, dMaxErr, sizeof(float), cudaMemcpyDeviceToHost);   // syncs
        if (maxErr < kMaxDensityError) break;
    }

    kernelUpdateVelocity<<<blocks, threads>>>((float4*)positions, (float4*)predictedPos, (float4*)velocities, numParticles, dt);  // v = (x* - x)/dt, x = x*
    kernelViscosity<<<blocks, threads>>>((float4*)positions, (float4*)velocities, (float4*)velTmp, grid, cellStart, numParticles, dt);
    std::swap(velocities, velTmp);
    cudaCheck(cudaGetLastError());
}

// Copy positions into the VBO and color each particle by speed. Once per frame.
__global__ void kernelWriteVBO(const float4* pos, const float4* vel,
                               float4* vboPos, uchar4* vboColor, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float4 v = vel[i];
    int id = (int)v.w;
    vboPos[id] = pos[i];
    RGBA8 c = speedToColor(v.x, v.y);
    vboColor[id] = make_uchar4(c.r, c.g, c.b, c.a);
}

void CudaRenderer::writeToVBO() {
    char* vboPtr;
    size_t bytes;
    cudaCheck(cudaGraphicsMapResources(1, &vboResource));
    cudaCheck(cudaGraphicsResourceGetMappedPointer((void**)&vboPtr, &bytes, vboResource));

    // Layout in SPH_sim.h: positions, then colors. The kernel writes the whole
    // buffer, which the WriteDiscard map flag set in setup() requires.
    int threads = kBlockSize;
    int blocks  = (numParticles + threads - 1) / threads;
    kernelWriteVBO<<<blocks, threads>>>((float4*)positions, (float4*)velocities, (float4*)vboPtr,
                                        (uchar4*)(vboPtr + vboColorOffset(numParticles)), numParticles);
    cudaCheck(cudaGetLastError());

    // Unmapping guarantees the kernel (and every one before it) finishes
    // before GL reads the buffer, so no cudaDeviceSynchronize() is needed.
    cudaCheck(cudaGraphicsUnmapResources(1, &vboResource));
}
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <utility>
#include <vector>
#include <math_constants.h>

#include "platformgl.h"          // must come before cuda_gl_interop.h
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

#include "cudaRenderer.h"
#include "simParams.h"
#include "sphKernels.h"
#include "colormap.h"
#include "helper_math.h"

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

CudaRenderer::CudaRenderer(int numParticles, unsigned int seed, float boxScale)
    : SPH_sim(seed, boxScale), numParticles(numParticles),
      positions(nullptr), velocities(nullptr), densities(nullptr), nearDensities(nullptr), predictedPos(nullptr),
      posTmp(nullptr), velTmp(nullptr), predPosTmp(nullptr), cellStart(nullptr), rank(nullptr), vboResource(nullptr) {}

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
        float influence = viscositySmoothingKernel(kSmoothingRadius, dot(d, d));
        float4 vj = velocities[particle];
        viscosity += make_float3(vj.x - vel.x, vj.y - vel.y, vj.z - vel.z) * influence;
    });

    return viscosity * kViscosityStrength;
}

// A = summation {A_j / p_j * ∇W} = summation {∇W}
__device__ float3 calculateDensityGradient(const float4* positions, float4 pos, float* densities, int n) {
    float4 grad = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int particle = 0; particle < n; particle++) {
        float4 d = positions[particle] - pos;

        float dst_squared = dot(d, d);
        if (dst_squared <= __FLT_EPSILON__) continue;

        float dst = sqrt(dst_squared);
        float4 dir = d / dst;

        grad += -dir * smoothingKernelDerivative(kSmoothingRadius, dst);
    }

    float3 res = make_float3(grad.x, grad.y, grad.z);
    return res; 
}

// A = summation {A_j / p_j * ∇W} = summation {∇W}
__device__ float4 calculatePressureForce(const float4* positions, float4 pos, const float* densities, const float* nearDensities,
                                         int particle, Grid grid, const int* cellStart) {
    float4 pressure = make_float4(0.f, 0.f, 0.f, 0.f);
    float myDensity = densities[particle];
    float myNearDensity = nearDensities[particle];
    grid.forEachNeighbor(pos.x, pos.y, cellStart, [&](int i) {
        float4 d = positions[i] - pos;

        float dst_squared = dot(d, d);
        if (dst_squared <= __FLT_EPSILON__) return;

        float dst = sqrt(dst_squared);
        float4 dir = d / dst;

        float densityNeighbor = densities[i];
        float sharedPressure = calculateSharedPressure(myDensity, densityNeighbor);

        pressure += sharedPressure * dir * smoothingKernelDerivative(kSmoothingRadius, dst) / densityNeighbor;

        // Near pressure which is alwasy repulsive
        float nearDensityNeighbor = nearDensities[i];
        float sharedNearPressure = calculateSharedNearPressure(myNearDensity, nearDensityNeighbor);
        pressure += sharedNearPressure * dir * nearDensityKernelDerivative(kSmoothingRadius, dst) / nearDensityNeighbor;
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

// Predict future positions based on current velocity
__global__ void kernelPredict(const float4* pos, float4* vel, float4* pred, int n, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float4 p = pos[i];
    float4 v = vel[i];
    v.y += kGravity * dt;
    vel[i] = v;
    pred[i] = make_float4(p.x + v.x * kPredictLookahead, p.y + v.y * kPredictLookahead, 0.f, 0.f);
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
    int threads = 256;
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
    int threads = 256;
    int blocks  = (numParticles + threads - 1) / threads;
    kernelPredict<<<blocks, threads>>>((float4*)positions, (float4*)velocities, (float4*)predictedPos, numParticles, dt);
    buildGrid(); // TODO may be appropriate to only build grid once per display step than sim step, or only build once every k*dt seconds

    kernelDensities<<<blocks, threads>>>((float4*)predictedPos, densities, nearDensities, grid, cellStart, numParticles);
    kernelPressures<<<blocks, threads>>>((float4*)predictedPos, (float4*)velocities, densities, nearDensities, grid, cellStart, numParticles, dt);
    kernelViscosity<<<blocks, threads>>>((float4*)predictedPos, (float4*)velocities, (float4*)velTmp, grid, cellStart, numParticles, dt);
    std::swap(velocities, velTmp);
    kernelStep<<<blocks, threads>>>((float4*)positions, (float4*)velocities, densities, grid, numParticles, dt);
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
    int threads = 256;
    int blocks  = (numParticles + threads - 1) / threads;
    kernelWriteVBO<<<blocks, threads>>>((float4*)positions, (float4*)velocities, (float4*)vboPtr,
                                        (uchar4*)(vboPtr + vboColorOffset(numParticles)), numParticles);
    cudaCheck(cudaGetLastError());

    // Unmapping guarantees the kernel (and every one before it) finishes
    // before GL reads the buffer, so no cudaDeviceSynchronize() is needed.
    cudaCheck(cudaGraphicsUnmapResources(1, &vboResource));
}
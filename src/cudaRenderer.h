#pragma once
#include "SPH_sim.h"

struct cudaGraphicsResource;

// Mark the part of a run that a profiler should record, for
// "nsys profile --capture-range=cudaProfilerApi". No-ops otherwise.
void profilerStart();
void profilerStop();

class CudaRenderer : public SPH_sim {
private:
    int numParticles;
    float* positions;       // n * float4
    float* velocities;      // n * float4
    float* densities;       // n * float
    float* nearDensities;   // n * float
    float* predictedPos;    // n * float4
    float* predPosTmp;      // n * float4
    float* lambdas;         // n * float, PBF λ per particle
    float* dMaxErr;         // 1 float, PBF max C_i of the current iteration
    float* posTmp;
    float* velTmp;
    int* cellStart;
    int* rank;
    cudaGraphicsResource* vboResource;
    bool usePBF;
    bool useGS;

    void buildGrid();
    void stepPBF(float dt);

public:
    CudaRenderer(int numParticles, unsigned int seed, float boxScale = 1.f, bool usePBF = false, bool useGS = false);
    ~CudaRenderer();

    int  getNumParticles() const override { return numParticles; }
    void setup(unsigned int vbo) override;
    void step(float dt) override;
    void writeToVBO() override;
};
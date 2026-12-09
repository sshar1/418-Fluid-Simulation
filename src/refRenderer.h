#pragma once
#include <vector>
#include "SPH_sim.h"

class RefRenderer : public SPH_sim {
public:
    struct Float4 { float x, y, z, w; };   // same layout as CUDA's float4

private:
    int n;
    unsigned int vbo;
    bool usePBF, useGS;
    std::vector<Float4> pos, vel, pred;    // vel.w holds the particle id
    std::vector<Float4> posTmp, velTmp, predTmp;
    std::vector<float> densities, nearDensities, lambdas;
    std::vector<int> cellStart, rank;
    std::vector<unsigned char> colors;     // 4 bytes (RGBA) per particle filled in writeToVBO

    void predict(float dt, float lookahead);
    void buildGrid();
    void applyViscosity(const std::vector<Float4>& at, float dt);
    void stepSPH(float dt);
    void stepPBF(float dt);
    float jacobiIteration();
    float gaussSeidelIteration();
    void gaussSeidelCell(int cx, int cy, float& maxErr);
    Float4 clampToBox(Float4 p) const;

public:
    RefRenderer(int numParticles, unsigned int seed, float boxScale = 1.f, bool usePBF = false, bool useGS = false);
    ~RefRenderer() {}
    int  getNumParticles() const override { return n; }
    void setup(unsigned int vbo) override;
    void step(float dt) override;
    void writeToVBO() override;
};

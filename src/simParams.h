#pragma once

// ---- Time ----
constexpr float kDt = 1.f / 240.f;
constexpr int   kMaxStepsPerFrame = 8;
constexpr float kTimeScale = 1.f;

// ---- World ----
constexpr int   kNumParticles   = 3000;
constexpr float kBoundsW        = 16.f;
constexpr float kBoundsH        = 9.f;
constexpr float kParticleRadius = 0.05f;

// ---- Sim Params ----
constexpr float kTargetDensity  = 50.f;
constexpr float kPressureMult   = 500.f;
constexpr float kNearPressureMult = 25.f;
constexpr float kPredictLookahead = 1.f / 120.f; // How far ahead to predict position

// ---- Forces ----
constexpr float kGravity          = -9.8f;
constexpr float kCollisionDamping = 0.9f;   // fraction of speed kept after a bounce
constexpr float kSmoothingRadius  = 0.35f;   // smoothing radius for density
constexpr float kViscosityStrength = 0.65f;

// ---- Rendering ----
constexpr float kColorMaxSpeed = 4.f;      // speed drawn white

// ---- Initial state ----
constexpr unsigned int kSeed = 418;
constexpr float kSpawnVx = 0.f, kSpawnVy = 0.f;

// ---- Numeric Constants ----
constexpr float kPi = 3.14159265f;
constexpr float kH4 = kSmoothingRadius * kSmoothingRadius * kSmoothingRadius * kSmoothingRadius;
constexpr float kSpikyNorm      = 6.f  / (kPi * kH4);   // W  = (h - d)^2 * kSpikyNorm
constexpr float kSpikyDerivNorm = 12.f / (kPi * kH4);   // W' = (d - h)   * kSpikyDerivNorm
constexpr float kH5 = kH4 * kSmoothingRadius;
constexpr float kNearNorm       = 10.f / (kPi * kH5);   // W  = (h - d)^3 * kNearNorm   (near density)
constexpr float kNearDerivNorm  = 30.f / (kPi * kH5);   // W' = -(h - d)^2 * kNearDerivNorm
constexpr float kH8 = kH4 * kH4;
constexpr float kPoly6Norm      = 4.f  / (kPi * kH8);   // W  = (h^2 - d^2)^3 * kPoly6Norm (viscosity)
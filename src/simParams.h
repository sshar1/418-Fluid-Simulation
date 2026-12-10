#pragma once

// ---- Time ----
constexpr float kDt    = 1.f / 240.f;   // explicit SPH: stiff pressure needs small steps
constexpr float kDtPBF = 1.f / 60.f;    // PBF: stable at much larger steps
constexpr int   kMaxStepsPerFrame = 8;
constexpr double kMaxSimSecsPerFrame = 1.0 / 30.0;   // wall time a frame may spend stepping (see fixedStepper.h)
constexpr float kTimeScale = 1.f;

// ---- World ----
constexpr int   kNumParticles   = 100000;
constexpr float kBoundsW        = 80.f; // 16
constexpr float kBoundsH        = 50.f;
constexpr float kParticleRadius = 0.05f;

// ---- Sim Params ----
constexpr float kTargetDensity  = 50.f;
constexpr float kPressureMult   = 2000.f;
constexpr float kNearPressureMult = 25.f;
constexpr float kPredictLookahead = 1.f / 120.f; // How far ahead to predict position

// ---- PBF ----
constexpr int   kMaxIters        = 10;     // cap on solver iterations per step
extern int gMaxIters;                      // the cap the solvers use: kMaxIters unless --bench sets --iters
constexpr float kMaxDensityError = 0.01f;  // stop once max C_i < 1% compression
// Epsilon in lambda: shrinks each correction so it doesn't overshoot. Each
// solver needs its own value:
//  - Jacobi: all neighbors fix the same crowding at the same time, so full
//    corrections add up and overshoot. At 1 the fluid never comes to rest.
//  - Gauss-Seidel: particles take turns and see each other's moves, so it can
//    take nearly the full correction. 10 only slows its convergence.
constexpr float kPBFRelaxationJacobi = 10.f;
constexpr float kPBFRelaxationGS     = 1.f;

// ---- Forces ----
constexpr float kGravity          = -9.8f;
constexpr float kCollisionDamping = 0.9f;   // fraction of speed kept after a bounce
constexpr float kSmoothingRadius  = 0.35f;   // smoothing radius for density
constexpr float kViscosityStrength = 0.65f;

// ---- CUDA launch ----
// Threads per block. kBlockSize is for the one-thread-per-particle kernels.
// kGSBlockSize is for kernelGSColor, which runs one warp per cell.
constexpr int kBlockSize   = 256;
constexpr int kGSBlockSize = 128;
static_assert(kBlockSize % 32 == 0 && kBlockSize <= 1024, "kBlockSize must be a multiple of 32, at most 1024");
static_assert(kGSBlockSize % 32 == 0 && kGSBlockSize <= 1024, "kernelGSColor needs whole warps: multiple of 32, at most 1024");

// ---- Rendering ----
constexpr float kColorMaxSpeed = 4.f;      // speed drawn white

// ---- Initial state ----
constexpr unsigned int kSeed = 418;
constexpr float kSpawnVx = 0.f, kSpawnVy = 0.f;

// ---- Numeric Constants ----
constexpr float kPi = 3.14159265f;
constexpr float kH2 = kSmoothingRadius * kSmoothingRadius;   // neighbors with d^2 >= kH2 add nothing
constexpr float kH4 = kSmoothingRadius * kSmoothingRadius * kSmoothingRadius * kSmoothingRadius;
constexpr float kSpikyNorm      = 6.f  / (kPi * kH4);   // W  = (h - d)^2 * kSpikyNorm
constexpr float kSpikyDerivNorm = 12.f / (kPi * kH4);   // W' = (d - h)   * kSpikyDerivNorm
constexpr float kH5 = kH4 * kSmoothingRadius;
constexpr float kNearNorm       = 10.f / (kPi * kH5);   // W  = (h - d)^3 * kNearNorm   (near density)
constexpr float kNearDerivNorm  = 30.f / (kPi * kH5);   // W' = -(h - d)^2 * kNearDerivNorm
constexpr float kH8 = kH4 * kH4;
constexpr float kPoly6Norm      = 4.f  / (kPi * kH8);   // W  = (h^2 - d^2)^3 * kPoly6Norm (viscosity)
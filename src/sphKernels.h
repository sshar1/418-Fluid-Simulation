#pragma once

#include <math.h>
#include "hostDevice.h"
#include "simParams.h"

HOST_DEVICE inline float densityToPressure(float density) {
    return kPressureMult * (density - kTargetDensity);
}

HOST_DEVICE inline float smoothingKernel(float radius, float dst2) {
    float dst = sqrtf(dst2);
    if (dst >= radius) return 0;
    return (radius - dst) * (radius - dst) * kSpikyNorm;
}

HOST_DEVICE inline float smoothingKernelDerivative(float radius, float dst) {
    if (dst >= radius) return 0;
    return (dst - radius) * kSpikyDerivNorm;
}

HOST_DEVICE inline float nearDensityKernel(float radius, float dst2) {
    float dst = sqrtf(dst2);
    if (dst >= radius) return 0;
    float v = radius - dst;
    return v * v * v * kNearNorm;
}

HOST_DEVICE inline float nearDensityKernelDerivative(float radius, float dst) {
    if (dst >= radius) return 0;
    float v = radius - dst;
    return -v * v * kNearDerivNorm;
}

// No target density, so near pressure is never negative: it only ever pushes apart
HOST_DEVICE inline float nearDensityToPressure(float nearDensity) {
    return kNearPressureMult * nearDensity;
}

HOST_DEVICE inline float calculateSharedNearPressure(float nearDensity1, float nearDensity2) {
    return (nearDensityToPressure(nearDensity1) + nearDensityToPressure(nearDensity2)) / 2;
}

// Poly6 kernel, as in Sebastian's viscosity. Smooth and flat near d = 0, so very
// close neighbors don't dominate. Takes the squared distance, so no sqrt.
HOST_DEVICE inline float viscositySmoothingKernel(float radius, float dst2) {
    float r2 = radius * radius;
    if (dst2 >= r2) return 0;
    float v = r2 - dst2;
    return v * v * v * kPoly6Norm;
}

HOST_DEVICE inline float calculateSharedPressure(float density1, float density2) {
    float pressure1 = densityToPressure(density1);
    float pressure2 = densityToPressure(density2);
    return (pressure1 + pressure2) / 2;
}

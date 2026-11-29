#pragma once
#include "SPH_sim.h"

// Headless mode for running over ssh with no display. See stream.cpp.
int runStream(SPH_sim* sim, float dt);

bool makeOffscreenContext();

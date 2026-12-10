#pragma once

// Times the CPU reference and the CUDA sim on the same scene.
//   skipSecs: simulated seconds to run (untimed) before timing, e.g. to let the block land
//   runCPU:   false skips the CPU reference, which is very slow at 1M particles
int runBenchmark(int n, float boxScale, int steps, float skipSecs, bool usePBF, bool useGS, bool runCPU);

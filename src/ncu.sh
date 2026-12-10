# Hardware counters for the neighbor kernels 
# --profile-from-start off: only kernels in the timed loop (after the 3 s skip) are profiled.
# -c 10: SPH 5 steps x 2 kernels, Jacobi 5 iterations x 2 kernels, Gauss-Seidel 9 colors + 1.
K='regex:kernelDensities|kernelPressures|kernelLambda|kernelDeltaX|kernelGSColor'
NCU="ncu --profile-from-start off -k $K -c 10 --csv --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --metrics smsp__thread_inst_executed_per_inst_executed.ratio"
for p in 100000:1 300000:1.7321; do N=${p%:*}; S=${p#*:}
  $NCU ./render --bench $N $S 5 --skip 3 gpu        > ncu_sph_$N.txt 2>&1
  $NCU ./render --bench $N $S 1 pbf --skip 3 gpu    > ncu_jacobi_$N.txt 2>&1
  $NCU ./render --bench $N $S 1 pbf gs --skip 3 gpu > ncu_gs_$N.txt 2>&1
done

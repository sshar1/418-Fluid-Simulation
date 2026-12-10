for p in 100000:1 1000000:3.1623; do N=${p%:*}; S=${p#*:}
  P="nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --stats=true -f true"
  $P -o sph_$N    ./render --bench $N $S 240 --skip 3 gpu        > sph_$N.txt 2>&1
  $P -o jacobi_$N ./render --bench $N $S 60 pbf --skip 3 gpu     > jacobi_$N.txt 2>&1
  $P -o gs_$N     ./render --bench $N $S 60 pbf gs --skip 3 gpu  > gs_$N.txt 2>&1
done
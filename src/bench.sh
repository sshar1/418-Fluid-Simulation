SIZES="10000:0.3162 30000:0.5477 100000:1 300000:1.7321"
for r in 1 2 3; do                      # GPU only, 3 repeats
  for p in $SIZES 1000000:3.1623; do N=${p%:*}; S=${p#*:}
    ./render --bench $N $S 240 --skip 3 gpu
    ./render --bench $N $S 60 pbf --skip 3 gpu
    ./render --bench $N $S 60 pbf gs --skip 3 gpu
  done
done
for p in $SIZES; do N=${p%:*}; S=${p#*:}  # CPU + GPU once, for speedup
  ./render --bench $N $S 240 --skip 3
  ./render --bench $N $S 60 pbf --skip 3
  ./render --bench $N $S 60 pbf gs --skip 3
done
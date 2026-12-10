# Fluid quality
# 100k particles. Settle for 15 s, time the next second, then measure the density error
# and speed over the second after that.
for it in 2 4 6 10; do
  ./render --bench 100000 1 60 pbf --skip 15 --iters $it quality gpu
  ./render --bench 100000 1 60 pbf gs --skip 15 --iters $it quality gpu
done
for hz in 240 180 120 60; do   # largest stable time step for SPH
  ./render --bench 100000 1 $hz --skip 15 --hz $hz quality gpu
done

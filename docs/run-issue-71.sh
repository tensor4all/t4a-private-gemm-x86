#!/usr/bin/env bash
# From the repository root, within the benchmark allocation.
set -eu
unset GEMM_71_STRIPS POPULATE TOUCHED CHECK_FAULTS
run=(cargo test --release --features bench-internals --test first_touch -- --ignored --nocapture)
for k in 65 2000; do
    for t in 16 32 60; do
        K=$k THREADS=$t REPS=3 "${run[@]}"
        for mode in all first; do
            K=$k THREADS=$t REPS=3 GEMM_71_STRIPS=$mode CHECK_FAULTS=1 "${run[@]}"
        done
        K=$k THREADS=$t REPS=3 POPULATE=1 CHECK_FAULTS=1 "${run[@]}"
    done
done
for shape in '2000 2000' '62500 500' '500 62500' '500 250000'; do
    read -r m n <<< "$shape"
    for t in 1 8 16 32 60; do
        for mode in baseline all first; do
            M=$m N=$n K=2000 THREADS=$t REPS=5 TOUCHED=1 GEMM_71_STRIPS=$mode "${run[@]}"
        done
    done
done

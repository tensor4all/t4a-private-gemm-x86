#!/usr/bin/env bash
# From the repository root, within the benchmark allocation.
# default: wide rule above depth 64 (wide shapes S >= 4 * dom width); at depth <= 64 every shape needs S >= 2 * dom width
# off: per-job baseline (PRIVATE_GEMM_X86_STRIP_CLAIM=0)
# all/first: forced test overrides (GEMM_71_STRIPS), including non-wide shapes
set -eu
unset GEMM_71_STRIPS PRIVATE_GEMM_X86_STRIP_CLAIM POPULATE TOUCHED CHECK_FAULTS
run=(cargo test --release --features bench-internals --test first_touch -- --ignored --nocapture)
for k in 65 2000; do
    for t in 16 32 60; do
        K=$k THREADS=$t REPS=3 CHECK_FAULTS=1 "${run[@]}"
        K=$k THREADS=$t REPS=3 PRIVATE_GEMM_X86_STRIP_CLAIM=0 CHECK_FAULTS=0 "${run[@]}"
        for mode in all first; do
            K=$k THREADS=$t REPS=3 GEMM_71_STRIPS=$mode CHECK_FAULTS=1 "${run[@]}"
        done
        K=$k THREADS=$t REPS=3 POPULATE=1 CHECK_FAULTS=1 "${run[@]}"
    done
done
for shape in '2000 2000' '62500 2000' '500 62500' '500 250000'; do
    read -r m n <<< "$shape"
    for t in 1 8 16 32 60; do
        for mode in off default all first; do
            case "$mode" in
                off) envs=(PRIVATE_GEMM_X86_STRIP_CLAIM=0) ;;
                default) envs=() ;;
                all|first) envs=(GEMM_71_STRIPS="$mode") ;;
            esac
            M=$m N=$n K=2000 THREADS=$t REPS=5 TOUCHED=1 "${envs[@]}" "${run[@]}"
        done
    done
done

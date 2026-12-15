# Changelog

## [0.1.33] - 2026-12-16

- Republish of the 0.1.32 content (#42, #43, #40) with `[package.metadata.release] target = "x86_64-unknown-linux-gnu"`, so the crates.io archive is built for x86-64 (0.1.32 never reached crates.io).

## [0.1.32] - 2026-12-15

- #42: Fixed `MilliPar`'s tall-and-skinny block decision by comparing rows with an L3 threshold expressed in rows rather than bytes.
- #43: Aligned the parallel tall-block decision with the serial aspect-ratio check, removed the unused `nf` calculation, and added regression tests for tall and non-tall blocks.
- #40: Added caller-owned per-L3-domain packing storage for parallel GEMM and made packing and stack workspace sizes depend on the product shape.
- Not included: wider tasks for tall blocks (#42 item 3), pending measurements.

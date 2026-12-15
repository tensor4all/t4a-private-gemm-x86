# Changelog

## [0.1.32] - 2026-12-15

- #42: Fixed `MilliPar`'s tall-and-skinny block decision by comparing rows with an L3 threshold expressed in rows rather than bytes.
- #43: Aligned the parallel tall-block decision with the serial aspect-ratio check, removed the unused `nf` calculation, and added regression tests for tall and non-tall blocks.
- #40: Added caller-owned per-L3-domain packing storage for parallel GEMM and made packing and stack workspace sizes depend on the product shape.
- Not included: wider tasks for tall blocks (#42 item 3), pending measurements.

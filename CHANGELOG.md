# Changelog

## [Unreleased]

- #37: Added `gemm_team` / `gemm_team_scratch` with `DomainSlot` and `TeamScratch` (the same shape as `t4a-gemm`'s team entry). Domains arrive as a per-participant map, so members of one domain need not have adjacent indices. Each domain's job counter and pack flags now live in that domain's own storage next to its packed slabs. The entry makes no allocation for up to 64 domains, and `per_member` is always 0.
- #12: With `gemm_team`, every byte of a domain's storage is first written by a member of that domain, never by the calling thread (for up to 256 domains), so a domain cut inside one NUMA node keeps its packed slabs, flags and counter on that node, whatever order the fork starts its members in. The default `gemm_with` path, which uses the thread-local `MEM`, is unchanged.
- #13 (item 1): At small depth (depth block <= 64), when a domain's job range has at least two column strips per member, members now claim a whole column strip per counter increment. This applies to every parallel entry. `PRIVATE_GEMM_X86_STRIP_CLAIM=0` turns it off for same-binary A/B runs.
- #37, #47: `gemm_stack_bytes` and `gemm_packing_bytes` are now monotone upper bounds over every product of at most `nrows x ncols x depth`: they never decrease in any dimension, take a shape-independent number of steps, and stay well under L2/L3 for small shapes, so one stack or per-domain slab sized for the largest product serves every smaller product. `gemm_stack_bound` and `gemm_packing_bound` are the same queries, and `gemm_team_scratch_bound` is the matching team query. `gemm_with_packing` reuses caller slabs across products, with tests for slab reuse and per-domain isolation. Grid tests check both properties for all dtypes and both instruction sets. The tall-rhs column bound uses `(2 m + 1) / 3`, the exact admission of the tall test `m >= 3 n / 2`.
- Not measured: none of the above has a performance measurement yet. The multi-node acceptance runs (#37, #12) and the small-depth width sweep (#13) are pending on a NUMA host.

## [0.1.33] - 2026-12-16

- Republish of the 0.1.32 content (#42, #43, #40) with `[package.metadata.release] target = "x86_64-unknown-linux-gnu"`, so the crates.io archive is built for x86-64 (0.1.32 never reached crates.io).

## [0.1.32] - 2026-12-15

- #42: Fixed `MilliPar`'s tall-and-skinny block decision by comparing rows with an L3 threshold expressed in rows rather than bytes.
- #43: Aligned the parallel tall-block decision with the serial aspect-ratio check, removed the unused `nf` calculation, and added regression tests for tall and non-tall blocks.
- #40: Added caller-owned per-L3-domain packing storage for parallel GEMM and made packing and stack workspace sizes depend on the product shape.
- Not included: wider tasks for tall blocks (#42 item 3), pending measurements.

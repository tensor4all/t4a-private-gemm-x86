# Changelog

## [Unreleased]

- #37: Added `gemm_team` / `gemm_team_scratch` with `DomainSlot` and `TeamScratch` (the same shape as `t4a-gemm`'s team entry). Domains arrive as a per-participant map, so members of one domain need not have adjacent indices. Each domain's job counter and pack flags now live in that domain's own storage next to its packed slabs. The entry makes no allocation for up to 64 domains, and `per_member` is always 0.
- #12: With `gemm_team`, every byte of a domain's storage is first written by a member of that domain, never by the calling thread (for up to 256 domains), so a domain cut inside one NUMA node keeps its packed slabs, flags and counter on that node, whatever order the fork starts its members in.
- #12 (default `gemm_with` / `gemm_with_scratch` on a `Fork`): on Linux hosts with more than one NUMA node, the calling thread's `MEM` packing buffer is a 2 MiB-aligned allocation first-touched in 2 MiB stripes across the fork's distinct NUMA nodes (node ids sorted ascending; stripe `s` belongs to `nodes[s % nodes.len()]`), independent of member start order. Off Linux and on a single-node host the path is unchanged. `PRIVATE_GEMM_X86_NUMA=0` disables it for A/B runs.
- #13 (item 2): each product attempts to bind the full tracked range to the fork's node set using `mbind` with `MPOL_BIND` and `MPOL_MF_MOVE`. This disables automatic NUMA balancing on the bound range when successful, but does not prevent external migration. When the node set changes or pages were already resident, `move_pages` attempts to recover the stripe placement. Bind and pre-free policy reset are best effort. A failed bind or stripe migration leaves placement invalid so later products retry both. NUMA mappings are unmapped on release, even if policy reset fails. Off Linux and on single-node hosts the previous page-sized buffer is unchanged.
- #13 (item 1): At small depth (depth block <= 64), when a domain's job range has at least two column strips per member, members now claim a whole column strip per counter increment. This applies to every parallel entry. `PRIVATE_GEMM_X86_STRIP_CLAIM=0` turns it off for same-binary A/B runs.
- #47: Added `gemm_stack_bound(dtype, instr, nrows, ncols, depth)`, an upper bound on `gemm_stack_bytes` over every product of at most `nrows x ncols x depth` that never decreases in any dimension and takes a shape-independent number of steps, so one stack sized by it serves `gemm_with_stack` for every smaller product. `gemm_stack_bytes` stays exact and unchanged. A grid test checks both properties for all dtypes and both instruction sets. The tall-rhs column bound uses `(2 m + 1) / 3`, the exact admission of the tall test `m >= 3 n / 2`.
- #37, #47: Added `gemm_packing_bound` and `gemm_team_scratch_bound`, the same kind of monotone upper bound for the parallel path (`gemm_packing_bytes`) and the team path (`gemm_team_scratch(..).per_domain`), so a caller can size each domain's storage once for many products. The exact queries are unchanged. A grid test checks both properties, and one bound-sized storage per domain serves `gemm_team` for smaller products bit for bit.
- Not measured: none of the above has a performance measurement yet. Multi-node stripe placement was not timed. The multi-node acceptance runs (#37, #12) and the small-depth width sweep (#13) are pending on a NUMA host.

## [0.1.33] - 2026-12-16

- Republish of the 0.1.32 content (#42, #43, #40) with `[package.metadata.release] target = "x86_64-unknown-linux-gnu"`, so the crates.io archive is built for x86-64 (0.1.32 never reached crates.io).

## [0.1.32] - 2026-12-15

- #42: Fixed `MilliPar`'s tall-and-skinny block decision by comparing rows with an L3 threshold expressed in rows rather than bytes.
- #43: Aligned the parallel tall-block decision with the serial aspect-ratio check, removed the unused `nf` calculation, and added regression tests for tall and non-tall blocks.
- #40: Added caller-owned per-L3-domain packing storage for parallel GEMM and made packing and stack workspace sizes depend on the product shape.
- Not included: wider tasks for tall blocks (#42 item 3), pending measurements.

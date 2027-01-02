# Changelog

## 0.1.36 (2027-01-03)

- #71: for wide outputs (`ncols >= 2 * nrows`) above depth 64, the parallel strip claim now applies when the domain job range spans at least four column strips per member. At `depth <= 64` every orientation keeps the old small-depth rule (at least two column strips per member); non-wide outputs stay on the per-job queue above depth 64. `PRIVATE_GEMM_X86_STRIP_CLAIM=0` disables the claim; the `bench-internals` `GEMM_71_STRIPS=all|first` override still forces the old modes for measurements (`first` only on the first `Accum::Replace` block, later blocks on the per-job queue). `tests/first_touch.rs` checks the dispatch and the non-ignored fresh-output minor-fault regression.
- #68: a product without a fork no longer discards the packing buffer of its thread if a fork placed it on at most two NUMA nodes: it packs into it if it is large enough. A thread that alternates between products with and without a fork mapped, bound and touched a new buffer for every fork before. The thread then keeps the buffer after a small product too, with the capacity of its largest packing need, rounded up to 2 MiB when placed. Up to that rounding, the need is at most the estimated total L3 of the host for each operand, unless `mc` or `nc` is overridden. A placed buffer also reserves up to 2 MiB - 4 KiB of address space for its alignment. A buffer placed on more nodes is discarded as before: over 4 nodes a fork took up to 1.65 times as long in a kept buffer as in a new one.

## 0.1.35 (2026-12-29)

- #41: Run-time overrides for packing A/B (`PackPolicy::{Auto,Always,Never}`) and blocking (`kc`/`mc`/`nc`/`mf`/`nf`) via `GemmOverrides`, `set_overrides` / `overrides` or the once-read environment variables `PRIVATE_GEMM_X86_{PACK_A,PACK_B,KC,MC,NC,MF,NF}`. `last_used()` reports the values actually used (including when `Never` falls back to packing for non-unit-stride A). `mc`/`nc` overrides are for serial runs only: a parallel product panics when either is set. With no overrides set, behaviour is bit-for-bit identical to the previous release; `tests/runtime_overrides.rs` pins fixed-input default checksums recorded before the change.
- #62: Added the off-by-default `bench-probe` feature with `bench_probe::pack_b`, a benchmark-only probe of RHS packing. It is not part of the supported API.
- #65 (fixes #64): on a host with several NUMA nodes, the packing buffer of a fork is bound to the fork's nodes with `mbind(MPOL_BIND)` before its first touch, once per buffer. It is no longer touched, moved with `move_pages` and bound with `MPOL_MF_MOVE`: that cost the first product of a thread milliseconds even when no page had to move. Growth past the capacity or another set of nodes gets a new buffer. The binding keeps automatic NUMA balancing off the buffer (#13); a refused one is asked for again by the next product, on the same buffer. A later external migration is not undone.

## 0.1.34 (2026-12-17)

- #53 stack/packing size queries are monotone in the shape; slab reuse test added
- #54 gemm_with on a Fork: NUMA homing / mbind
- #55 NUMA packing gated behind the rayon feature
- #37: Added `gemm_team` / `gemm_team_scratch` with `DomainSlot` and `TeamScratch` (the same shape as `t4a-gemm`'s team entry). Domains arrive as a per-participant map, so members of one domain need not have adjacent indices. Each domain's job counter and pack flags now live in that domain's own storage next to its packed slabs. The entry makes no allocation for up to 64 domains, and `per_member` is always 0.
- #12: With `gemm_team`, every byte of a domain's storage is first written by a member of that domain, never by the calling thread (for up to 256 domains), so a domain cut inside one NUMA node keeps its packed slabs, flags and counter on that node, whatever order the fork starts its members in.
- #12 (default `gemm_with` / `gemm_with_scratch` on a `Fork`): on Linux hosts with more than one NUMA node, the calling thread's `MEM` packing buffer is a 2 MiB-aligned allocation first-touched in 2 MiB stripes across the fork's distinct NUMA nodes (node ids sorted ascending; stripe `s` belongs to `nodes[s % nodes.len()]`), independent of member start order. Off Linux and on a single-node host the path is unchanged. `PRIVATE_GEMM_X86_NUMA=0` disables it for A/B runs.
- #13 (item 2): each product attempts to bind the full tracked range to the fork's node set using `mbind` with `MPOL_BIND` and `MPOL_MF_MOVE`. This disables automatic NUMA balancing on the bound range when successful, but does not prevent external migration. When the node set changes or pages were already resident, `move_pages` attempts to recover the stripe placement. Bind and pre-free policy reset are best effort. A failed bind or stripe migration leaves placement invalid so later products retry both. NUMA mappings are unmapped on release, even if policy reset fails. Off Linux and on single-node hosts the previous page-sized buffer is unchanged. (Superseded by #65 in 0.1.35.)
- #13 (item 1): At small depth (depth block <= 64), when a domain's job range has at least two column strips per member, members now claim a whole column strip per counter increment. This applies to every parallel entry. `PRIVATE_GEMM_X86_STRIP_CLAIM=0` turns it off for same-binary A/B runs.
- #37, #47: `gemm_stack_bytes` and `gemm_packing_bytes` are now monotone upper bounds over every product of at most `nrows x ncols x depth`: they never decrease in any dimension, take a shape-independent number of steps, and stay well under L2/L3 for small shapes, so one stack or per-domain slab sized for the largest product serves every smaller product. `gemm_stack_bound` and `gemm_packing_bound` are the same queries, and `gemm_team_scratch_bound` is the matching team query. `gemm_with_packing` reuses caller slabs across products, with tests for slab reuse and per-domain isolation. Grid tests check both properties for all dtypes and both instruction sets. The tall-rhs column bound uses `(2 m + 1) / 3`, the exact admission of the tall test `m >= 3 n / 2`.
- Not measured: none of the above has a performance measurement yet. Multi-node stripe placement was not timed. The multi-node acceptance runs (#37, #12) and the small-depth width sweep (#13) are pending on a NUMA host.

## [0.1.33] - 2026-12-16

- Republish of the 0.1.32 content (#42, #43, #40) with `[package.metadata.release] target = "x86_64-unknown-linux-gnu"`, so the crates.io archive is built for x86-64 (0.1.32 never reached crates.io).

## [0.1.32] - 2026-12-15

- #42: Fixed `MilliPar`'s tall-and-skinny block decision by comparing rows with an L3 threshold expressed in rows rather than bytes.
- #43: Aligned the parallel tall-block decision with the serial aspect-ratio check, removed the unused `nf` calculation, and added regression tests for tall and non-tall blocks.
- #40: Added caller-owned per-L3-domain packing storage for parallel GEMM and made packing and stack workspace sizes depend on the product shape.
- Not included: wider tasks for tall blocks (#42 item 3), pending measurements.

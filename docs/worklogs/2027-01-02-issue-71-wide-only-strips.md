# Issue #71: wide-only default strip claim

Issue: [t4a-private-gemm-x86#71](https://github.com/tensor4all/t4a-private-gemm-x86/issues/71)
Branch: `prototype/71-first-touch`.

## Rule

At `depth <= 64` the parallel counter keeps the old small-depth rule (#13) for every
orientation: a claim takes a whole column strip when the domain's job range touches at
least `2 * dom_width` column strips. Above depth 64 the wide rule applies only to wide
outputs:

- `wide`: `ncols >= 2 * nrows` (the existing `wide` class of `milli_par_tiling`; the
  output orientation has already been normalised in `gemm_impl`);
- the domain's job range touches at least `4 * dom_width` column strips;
- unless `PRIVATE_GEMM_X86_STRIP_CLAIM=0` disables the claim.

Square and tall outputs stay on the per-job queue above depth 64. The `bench-internals`
`GEMM_71_STRIPS=all|first` test override still forces non-wide shapes onto the strip path
(`all` every depth block, `first` only the `Accum::Replace` block, later blocks staying on
the per-job queue) with the earlier `2 * dom_width` threshold, to reproduce the #71
measurements. The production default is not behind `bench-internals`.

Shapes admitted and excluded (f64, AVX2 geometry, `mf=2`, `nf=8` for wide; `ceil(N/32)`
strips):

- admitted: `500 x 62500` (1954 strips) and `500 x 250000` (7813 strips) at 1..60T;
  `500 x 2000` (63 strips) only where `63 >= 4 * dom_width` (8T: `63 >= 32`; not at
  16T/32T/60T, where it needs 64/128/240);
- excluded at depth > 64: square `2000 x 2000` (not wide; 63 strips), tall `62500 x 2000`
  (not wide; 63 strips), and any wide output whose domain job range has fewer than four
  strips per member. (At depth <= 64, every shape keeps the old two-strip rule; the keyaki
  controls all have depth 2000.)

## Measurements carried from the keyaki rows (tenferro-benchmark#747/#748, README §4.3; final wide-only rows in #757)

- Wide touched rows with forced strips (`GEMM_71_STRIPS=all`) win by 16.7 % to 35.5 %; hero
  `500 x 2000 x 250000` at 60T: 363.37 ms vs 519.93 ms for a kept output.
- Square/tall touched rows failed the 3 % gate with forced strips: `2000^3` 16T
  49.65 -> 55.34 ms (+11.46 % all, +8.62 % first); `62500 x 2000 x 500` 8T
  803.11 -> 1042.58 ms (+29.82 % all, +19.05 % first).
- `N = 2000` did not activate strips at 32/60T (`ceil(2000/32) = 63 < 64/120`).

## Local evo timing check (not a controlled measurement host)

AMD Ryzen AI 9 HX 470, 12 CPUs, SMT off, boost enabled, release build, `Avx256`, `f64`,
touched `C`, `REPS=3`, median ms. The 16T square cell oversubscribes the 12 CPUs. Modes:
`off` = `PRIVATE_GEMM_X86_STRIP_CLAIM=0` (per-job baseline), `default` = new wide-only rule,
`all` = forced `GEMM_71_STRIPS=all` (old prototype).

| shape | threads | off ms | default ms | default vs off | forced all ms | digest (all modes) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `2000 x 2000 x 2000` | 16 | 45.43 | 43.84 | -3.5 % (same code path, noise) | 53.72 (+18.2 %) | `962db8dc72654821` |
| `62500 x 2000 x 500` | 8 | 372.16 | 373.58 | +0.4 % | 409.05 (+9.9 %) | `030f9194ba91cb11` |
| `500 x 250000 x 2000` | 8 | 1827.72 | 1443.56 | -21.0 % | n/a (default already strips) | `500f28d988441524` |

The touched square/tall cells (depth 2000, above the non-wide depth-64 rule) stay at the
per-job baseline (the forced old mode still shows the regression); the wide cell is 21 %
faster with identical output bits.

## Verification

- `cargo test --release --features bench-internals --lib strip_claim -- --nocapture`
- `cargo test --profile ci --features bench-internals --test first_touch -- --nocapture --test-threads=1`
  (`strip_claim_wide_all_depths_non_wide_small_depth`: square/tall and wide shapes with
  fewer than four strips per member take the old small-depth strip path at depth 32 and no
  strip claims at depth 65, while wide shapes with four strips per member do at both;
  `wide_fresh_output_minor_faults`: non-ignored `getrusage` regression on a fresh 64 MiB
  wide `C`, asserting at most 1.25 minor faults per output page; the ignored 1 GiB harness
  `first_touch` asserts the same limit by default when `!touched` unless `CHECK_FAULTS=0`)
- `cargo test --release --features bench-internals --test team_gemm small_depth_strip_claim_covers_every_tile_once -- --nocapture`
- `cargo check --no-default-features --features bench-internals` and
  `cargo check --features bench-internals`
- CI runs `tests/first_touch.rs` with `bench-internals` and `--test-threads=1`.
- Local evo 8T untouched fault regression (`CHECK_FAULTS=1`, `REPS=1`):
  `500 x 250000 x 65` faults 244277 / 244141 pages; `500 x 250000 x 2000` faults
  244703 / 244141 pages, digest `500f28d988441524` (same as touched).

Not checked here: the full keyaki sweep (including 32/60T and 60T wide rows), the
getrusage fault regression on a 60-thread host, and hosted CI. No PR, merge or release.

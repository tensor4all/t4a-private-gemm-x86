//! `gemm_packing_bytes` / `gemm_packing_bound` and `gemm_team_scratch_bound` (#37, #47):
//! monotone upper bounds for the parallel and team size queries, so a caller can size one
//! storage per domain for many products.
//!
//! On the same kind of grid as `tests/stack_bound.rs`, for all 4 dtypes and both instruction sets
//! (size queries only, so an instruction set the host lacks is still checked):
//! - the public query never decreases along any of the three dimensions, and a stack sized by the
//!   larger shape serves every smaller shape (`gemm_with_stack` / `gemm_team` run-through tests);
//! - the exact-oracle dominance check lives in the crate unit test `monotone_queries_cover_exact_pages_on_grid`.
//!
//! It is a sample, not a proof; the argument is in the comments of
//! `pack_pages_par_bound_for_orientation` and `pack_pages_bound_for_orientation`.

#![cfg(target_arch = "x86_64")]

use private_gemm_x86::{DType, InstrSet, gemm_packing_bound, gemm_packing_bytes, gemm_team_scratch, gemm_team_scratch_bound};

const DTYPES: [DType; 4] = [DType::F32, DType::F64, DType::C32, DType::C64];
const INSTRS: [InstrSet; 2] = [InstrSet::Avx256, InstrSet::Avx512];

type Query = fn(DType, InstrSet, usize, usize, usize) -> usize;

fn axis(extra: &[usize]) -> Vec<usize> {
	let mut v: Vec<usize> = Vec::new();
	let mut p = 64usize;
	while p <= 1 << 17 {
		v.extend([p - 1, p, p + 1, p + p / 2]);
		p *= 2;
	}
	v.extend_from_slice(extra);
	v.sort_unstable();
	v.dedup();
	v
}

fn dims() -> Vec<usize> {
	axis(&[
		1, 2, 3, 5, 8, 12, 16, 23, 24, 25, 31, 32, 33, 47, 48, 49, 100, 2049, 2730, 2731, 4080, 4088, 6000, 10000, 20000, 40000, 70000,
	])
}

fn depths() -> Vec<usize> {
	axis(&[
		1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 255, 256, 257, 511, 512, 513, 514, 1023, 1024, 1025, 1536, 2048,
	])
	.into_iter()
	.filter(|&k| k <= 4096)
	.collect()
}

fn check_grid(name: &str, exact: Query, bound: Query) {
	let ms = dims();
	let ks = depths();
	let (nm, nk) = (ms.len(), ks.len());
	for dtype in DTYPES {
		for instr in INSTRS {
			let mut running = vec![0usize; nm * nm * nk];
			let mut bounds = vec![0usize; nm * nm * nk];
			let at = |i: usize, j: usize, l: usize| (i * nm + j) * nk + l;
			let mut worst = (0.0f64, (0, 0, 0));
			for i in 0..nm {
				for j in 0..nm {
					for l in 0..nk {
						let (m, n, k) = (ms[i], ms[j], ks[l]);
						let mut r = exact(dtype, instr, m, n, k);
						let b = bound(dtype, instr, m, n, k);
						for (prev, axis) in [
							(i.checked_sub(1).map(|i| at(i, j, l)), "nrows"),
							(j.checked_sub(1).map(|j| at(i, j, l)), "ncols"),
							(l.checked_sub(1).map(|l| at(i, j, l)), "depth"),
						] {
							if let Some(p) = prev {
								r = r.max(running[p]);
								assert!(bounds[p] <= b, "{name} {dtype:?} {instr:?}: bound decreases in {axis} at {m}x{n}x{k}");
							}
						}
						running[at(i, j, l)] = r;
						bounds[at(i, j, l)] = b;
						assert!(
							b >= r,
							"{name} {dtype:?} {instr:?} {m}x{n}x{k}: query {b} < max query {r} over smaller shapes"
						);
						let ratio = b as f64 / r as f64;
						if ratio > worst.0 {
							worst = (ratio, (m, n, k));
						}
					}
				}
			}
			println!(
				"{name} {dtype:?} {instr:?}: grid {nm}x{nm}x{nk}, largest query / running-max ratio {:.2} at {:?}",
				worst.0, worst.1
			);
		}
	}
}

#[test]
fn packing_monotone_queries_cover_smaller_grid_shape_and_never_decrease() {
	check_grid("gemm_packing_bound", gemm_packing_bytes, gemm_packing_bound);
}

#[test]
fn team_scratch_monotone_queries_cover_smaller_grid_shape_and_never_decrease() {
	check_grid(
		"gemm_team_scratch_bound",
		|d, i, m, n, k| gemm_team_scratch(d, i, m, n, k, 0).per_domain,
		|d, i, m, n, k| gemm_team_scratch_bound(d, i, m, n, k, 0).per_domain,
	);
}

#[test]
fn non_monotone_pair_from_the_stack_bound_pr_is_covered() {
	// `gemm_packing_bytes` of 2049x4096x511 exceeds that of 4096x4096x511 (F64 Avx256 on the host
	// that measured it): the bound of the larger shape covers both.
	for dtype in DTYPES {
		for instr in INSTRS {
			let small = gemm_packing_bytes(dtype, instr, 2049, 4096, 511);
			let big = gemm_packing_bytes(dtype, instr, 4096, 4096, 511);
			let bound = gemm_packing_bound(dtype, instr, 4096, 4096, 511);
			assert!(
				bound >= small && bound >= big,
				"{dtype:?} {instr:?}: bound {bound}, exact {big}, smaller {small}"
			);
		}
	}
}

#[test]
fn small_shapes_stay_small_and_zero_shapes_ask_nothing() {
	for dtype in DTYPES {
		for instr in INSTRS {
			assert_eq!(gemm_packing_bound(dtype, instr, 0, 64, 64), 0);
			assert_eq!(gemm_packing_bound(dtype, instr, 64, 0, 64), 0);
			assert_eq!(gemm_packing_bound(dtype, instr, 64, 64, 0), 0);
			assert_eq!(gemm_team_scratch_bound(dtype, instr, 64, 64, 0, 4).per_domain, 0);
			let exact = gemm_packing_bytes(dtype, instr, 64, 64, 64);
			let bound = gemm_packing_bound(dtype, instr, 64, 64, 64);
			println!(
				"{dtype:?} {instr:?}: 64^3 exact {exact} bound {bound}; 4096^3 exact {} bound {}",
				gemm_packing_bytes(dtype, instr, 4096, 4096, 4096),
				gemm_packing_bound(dtype, instr, 4096, 4096, 4096)
			);
			assert!(bound >= exact);
			assert!(bound <= 4 << 20, "{dtype:?} {instr:?}: 64^3 bound {bound}");
		}
	}
}

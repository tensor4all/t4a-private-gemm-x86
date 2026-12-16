//! `gemm_stack_bound` (#47): a monotone upper bound on `gemm_stack_bytes`.
//!
//! On a grid of shapes, for all 4 dtypes and both instruction sets (the queries only compute
//! sizes, so an instruction set the host lacks is still checked):
//! - the bound at a grid point is at least `gemm_stack_bytes` at every grid point below it in
//!   all three dimensions (a 3-D running maximum of the exact query);
//! - the bound never decreases along any of the three dimensions;
//! - the shapes #47 reported as non-monotone are covered by the bound of the larger shape.
//!
//! The grid is dense where the blocking changes (every size up to 64, the neighbours of the
//! 512 depth block, of powers of two and of the #47 shapes) and reaches past the tall-product
//! threshold of the largest L3s, so the packed-rhs branch is exercised.

#![cfg(target_arch = "x86_64")]

use private_gemm_x86::{DType, InstrSet, gemm_stack_bound, gemm_stack_bytes};

const DTYPES: [DType; 4] = [DType::F32, DType::F64, DType::C32, DType::C64];
const INSTRS: [InstrSet; 2] = [InstrSet::Avx256, InstrSet::Avx512];

fn axis(dense_to: usize, extra: &[usize]) -> Vec<usize> {
	let mut v: Vec<usize> = (1..=dense_to).collect();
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
	let mut v = axis(0, &[1, 2, 3, 5, 8, 12, 16, 24, 31, 32, 33, 47, 48, 49, 100, 2049, 4080, 4088, 6000, 10000, 20000, 40000, 70000]);
	v.retain(|&x| x > 0);
	v
}

fn depths() -> Vec<usize> {
	axis(0, &[1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 255, 256, 257, 511, 512, 513, 514, 1023, 1024, 1025, 1536, 2048])
		.into_iter()
		.filter(|&k| k <= 4096)
		.collect()
}

#[test]
fn bound_covers_every_smaller_grid_shape_and_never_decreases() {
	let ms = dims();
	let ks = depths();
	let (nm, nk) = (ms.len(), ks.len());
	for dtype in DTYPES {
		for instr in INSTRS {
			// running[i][j][l] = max of gemm_stack_bytes over grid shapes <= (ms[i], ms[j], ks[l])
			let mut running = vec![0usize; nm * nm * nk];
			let at = |i: usize, j: usize, l: usize| (i * nm + j) * nk + l;
			let mut worst_ratio = 0.0f64;
			for i in 0..nm {
				for j in 0..nm {
					for l in 0..nk {
						let mut r = gemm_stack_bytes(dtype, instr, ms[i], ms[j], ks[l]);
						if i > 0 {
							r = r.max(running[at(i - 1, j, l)]);
						}
						if j > 0 {
							r = r.max(running[at(i, j - 1, l)]);
						}
						if l > 0 {
							r = r.max(running[at(i, j, l - 1)]);
						}
						running[at(i, j, l)] = r;

						let b = gemm_stack_bound(dtype, instr, ms[i], ms[j], ks[l]);
						assert!(
							b >= r,
							"{dtype:?} {instr:?} {}x{}x{}: bound {b} < max exact {r} over smaller shapes",
							ms[i],
							ms[j],
							ks[l]
						);
						if i > 0 {
							let prev = gemm_stack_bound(dtype, instr, ms[i - 1], ms[j], ks[l]);
							assert!(prev <= b, "{dtype:?} {instr:?}: bound decreases in nrows at {}x{}x{}", ms[i], ms[j], ks[l]);
						}
						if j > 0 {
							let prev = gemm_stack_bound(dtype, instr, ms[i], ms[j - 1], ks[l]);
							assert!(prev <= b, "{dtype:?} {instr:?}: bound decreases in ncols at {}x{}x{}", ms[i], ms[j], ks[l]);
						}
						if l > 0 {
							let prev = gemm_stack_bound(dtype, instr, ms[i], ms[j], ks[l - 1]);
							assert!(prev <= b, "{dtype:?} {instr:?}: bound decreases in depth at {}x{}x{}", ms[i], ms[j], ks[l]);
						}
						worst_ratio = worst_ratio.max(b as f64 / r as f64);
					}
				}
			}
			println!("{dtype:?} {instr:?}: grid {nm}x{nm}x{nk}, largest bound / running-max ratio {worst_ratio:.2}");
		}
	}
}

#[test]
fn bound_covers_the_non_monotone_pairs_of_issue_47() {
	// (smaller, larger) shapes from #47, where the exact query of the larger is the smaller one.
	let pairs: [((usize, usize, usize), (usize, usize, usize)); 4] = [
		((64, 64, 513), (64, 64, 514)),
		((100, 100, 257), (100, 100, 1023)),
		((4080, 4080, 512), (4088, 4088, 512)),
		((2049, 4096, 511), (4096, 4096, 511)),
	];
	for dtype in DTYPES {
		for instr in INSTRS {
			for ((m0, n0, k0), (m1, n1, k1)) in pairs {
				let small = gemm_stack_bytes(dtype, instr, m0, n0, k0);
				let big = gemm_stack_bytes(dtype, instr, m1, n1, k1);
				let bound = gemm_stack_bound(dtype, instr, m1, n1, k1);
				assert!(bound >= small && bound >= big, "{dtype:?} {instr:?} {m1}x{n1}x{k1}: bound {bound}, exact {big}, smaller {small}");
			}
		}
	}
}

#[test]
fn small_shapes_stay_small_and_zero_shapes_ask_nothing() {
	for dtype in DTYPES {
		for instr in INSTRS {
			assert_eq!(gemm_stack_bound(dtype, instr, 0, 64, 64), 0);
			assert_eq!(gemm_stack_bound(dtype, instr, 64, 0, 64), 0);
			assert_eq!(gemm_stack_bound(dtype, instr, 64, 64, 0), 0);
			let exact = gemm_stack_bytes(dtype, instr, 64, 64, 64);
			let bound = gemm_stack_bound(dtype, instr, 64, 64, 64);
			let big = gemm_stack_bound(dtype, instr, 4096, 4096, 4096);
			println!(
				"{dtype:?} {instr:?}: 64^3 exact {exact} bound {bound}; 4096^3 exact {} bound {big}",
				gemm_stack_bytes(dtype, instr, 4096, 4096, 4096)
			);
			assert!(bound >= exact);
			// 64 x 64 x 64 packs at most two 64 x 64 panels (plus rounding and the AVX2 drivers'
			// L2-sized panels); far under any L3.
			assert!(bound <= 4 << 20, "{dtype:?} {instr:?}: 64^3 bound {bound}");
		}
	}
}

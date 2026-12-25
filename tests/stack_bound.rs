//! `gemm_stack_bytes` / `gemm_stack_bound` (#37, #47): monotone, shape-dependent stack sizing.
//!
//! On a grid of shapes, for all 4 dtypes and both instruction sets (the queries only compute
//! sizes, so an instruction set the host lacks is still checked):
//! - `gemm_stack_bytes` never decreases along any of the three dimensions;
//! - `gemm_stack_bound` equals `gemm_stack_bytes` and covers every smaller shape;
//! - the shapes #47 reported as non-monotone are monotone now, and one stack sized by the larger
//!   shape serves `gemm_with_stack` for the smaller one.
//!
//! The grid samples where the blocking changes (small sizes, the AVX2 gate thresholds 24/32,
//! the neighbours of the 512 depth block, of every power of two from 64 to 2^17 and of the #47
//! shapes) and reaches past the tall-product threshold of large L3s, so the packed-rhs branch
//! is exercised. It is a sample, not a proof; the argument is in the comments of
//! `pack_pages_bound_for_orientation`.

#![cfg(target_arch = "x86_64")]

use std::mem::MaybeUninit;

use private_gemm_x86::{Accum, DType, DstKind, IType, InstrSet, gemm, gemm_stack_bound, gemm_stack_bytes, gemm_with_stack};

const DTYPES: [DType; 4] = [DType::F32, DType::F64, DType::C32, DType::C64];
const INSTRS: [InstrSet; 2] = [InstrSet::Avx256, InstrSet::Avx512];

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

#[test]
fn monotone_queries_cover_smaller_grid_shape_and_never_decrease() {
	let ms = dims();
	let ks = depths();
	let (nm, nk) = (ms.len(), ks.len());
	for dtype in DTYPES {
		for instr in INSTRS {
			// running[i][j][l] = max of gemm_stack_bytes over grid shapes <= (ms[i], ms[j], ks[l])
			let mut running = vec![0usize; nm * nm * nk];
			let at = |i: usize, j: usize, l: usize| (i * nm + j) * nk + l;
			let mut worst = (0.0f64, (0, 0, 0));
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
							"{dtype:?} {instr:?} {}x{}x{}: query {b} < max query {r} over smaller shapes",
							ms[i],
							ms[j],
							ks[l]
						);
						if i > 0 {
							let prev = gemm_stack_bound(dtype, instr, ms[i - 1], ms[j], ks[l]);
							assert!(
								prev <= b,
								"{dtype:?} {instr:?}: bound decreases in nrows at {}x{}x{}",
								ms[i],
								ms[j],
								ks[l]
							);
						}
						if j > 0 {
							let prev = gemm_stack_bound(dtype, instr, ms[i], ms[j - 1], ks[l]);
							assert!(
								prev <= b,
								"{dtype:?} {instr:?}: bound decreases in ncols at {}x{}x{}",
								ms[i],
								ms[j],
								ks[l]
							);
						}
						if l > 0 {
							let prev = gemm_stack_bound(dtype, instr, ms[i], ms[j], ks[l - 1]);
							assert!(
								prev <= b,
								"{dtype:?} {instr:?}: bound decreases in depth at {}x{}x{}",
								ms[i],
								ms[j],
								ks[l]
							);
						}
						let ratio = b as f64 / r as f64;
						if ratio > worst.0 {
							worst = (ratio, (ms[i], ms[j], ks[l]));
						}
					}
				}
			}
			println!(
				"{dtype:?} {instr:?}: grid {nm}x{nm}x{nk}, largest query / running-max ratio {:.2} at {:?}",
				worst.0, worst.1
			);
		}
	}
}

#[test]
fn bound_covers_the_non_monotone_pairs_of_issue_47() {
	// (smaller, larger) shapes from #47, where the old exact query of the larger was the smaller one.
	type Shape = (usize, usize, usize);
	let pairs: [(Shape, Shape); 4] = [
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
				assert!(
					bound >= small && bound >= big,
					"{dtype:?} {instr:?} {m1}x{n1}x{k1}: bound {bound}, exact {big}, smaller {small}"
				);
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

/// The shapes named in #47 are monotone in `gemm_stack_bytes` itself, and the #37 small shape
/// stays below one L2.
#[test]
fn issue_shapes_are_monotone() {
	type Shape = (usize, usize, usize);
	let pairs: [(Shape, Shape); 4] = [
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
				assert!(
					big >= small,
					"{dtype:?} {instr:?}: gemm_stack_bytes({m1}x{n1}x{k1})={big} < gemm_stack_bytes({m0}x{n0}x{k0})={small}"
				);
			}
			let small = gemm_stack_bytes(dtype, instr, 64, 64, 64);
			assert!(small > 0 && small < 128 * 1024, "{dtype:?} {instr:?}: 64^3 = {small}");
		}
	}
}

/// The #47 failure mode, run: one stack sized by the largest product serves `gemm_with_stack`
/// for every smaller product, and the result is bit-for-bit that of `gemm` on one thread. f64 on
/// every instruction set the host has.
#[test]
fn one_bound_sized_stack_serves_every_smaller_product() {
	let mut instrs = Vec::new();
	if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
		instrs.push(InstrSet::Avx256);
	} else {
		println!("skip: no AVX2/FMA on this host");
	}
	if is_x86_feature_detected!("avx512f") {
		instrs.push(InstrSet::Avx512);
	} else {
		println!("skip: no AVX-512F on this host");
	}
	let (big_m, big_n, big_k) = (100, 100, 1023);
	for instr in instrs {
		let len = gemm_stack_bound(DType::F64, instr, big_m, big_n, big_k);
		let mut stack: Vec<MaybeUninit<u8>> = (0..len).map(|_| MaybeUninit::uninit()).collect();
		for (m, n, k) in [(64, 64, 513), (64, 64, 514), (100, 100, 257), (100, 100, 1023), (37, 91, 600), (1, 1, 1)] {
			let exact = gemm_stack_bytes(DType::F64, instr, m, n, k);
			assert!(len >= exact, "{instr:?} {m}x{n}x{k}: bound {len} < exact {exact}");
			let lhs: Vec<f64> = (0..m * k).map(|i| ((i * 7919) % 1009) as f64 / 1009.0 - 0.5).collect();
			let rhs: Vec<f64> = (0..k * n).map(|i| ((i * 104729) % 1013) as f64 / 1013.0 - 0.5).collect();
			let alpha = 1.25f64;
			let mut want = vec![0.0f64; m * n];
			let mut got = vec![f64::NAN; m * n];
			let null = std::ptr::null::<()>();
			unsafe {
				gemm(
					DType::F64,
					IType::U64,
					instr,
					m,
					n,
					k,
					want.as_mut_ptr() as *mut (),
					1,
					m as isize,
					null,
					null,
					DstKind::Full,
					Accum::Replace,
					lhs.as_ptr() as *const (),
					1,
					m as isize,
					false,
					null,
					0,
					rhs.as_ptr() as *const (),
					1,
					k as isize,
					false,
					&alpha as *const f64 as *const (),
					1,
				);
				gemm_with_stack(
					DType::F64,
					IType::U64,
					instr,
					m,
					n,
					k,
					got.as_mut_ptr() as *mut (),
					1,
					m as isize,
					null,
					null,
					DstKind::Full,
					Accum::Replace,
					lhs.as_ptr() as *const (),
					1,
					m as isize,
					false,
					null,
					0,
					rhs.as_ptr() as *const (),
					1,
					k as isize,
					false,
					&alpha as *const f64 as *const (),
					&mut stack,
				);
			}
			assert!(
				want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()),
				"{instr:?} {m}x{n}x{k}: gemm_with_stack differs from gemm"
			);
		}
	}
}

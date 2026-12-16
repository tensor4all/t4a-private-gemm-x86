//! Without the `rayon` feature the kernel is serial: `gemm_with` must not call `fork.run` (not
//! even the NUMA discovery run in `place_packing_for_fork`) and must not touch NUMA placement.
//! Fixed small inputs; the mock fork panics if it is ever run.

#![cfg(all(target_arch = "x86_64", not(feature = "rayon")))]

use private_gemm_x86::{Accum, DType, DstKind, Fork, IType, InstrSet, gemm, gemm_with};

/// Panics if the serial path ever tries to dispatch the fork.
struct PanicFork(usize);

impl Fork for PanicFork {
	fn width(&self) -> usize {
		self.0
	}
	fn run(&self, _f: &(dyn Fn(usize) + Sync)) {
		panic!("gemm_with ran a fork without the rayon feature");
	}
}

#[test]
fn no_rayon_gemm_with_does_not_run_fork() {
	let instr = if is_x86_feature_detected!("avx512f") {
		InstrSet::Avx512
	} else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
		InstrSet::Avx256
	} else {
		println!("skip: no AVX2/FMA or AVX-512F on this host");
		return;
	};
	let (m, n, k) = (64usize, 48usize, 32usize);
	let a: Vec<f64> = (0..m * k).map(|i| (i % 7) as f64 - 3.0).collect();
	let b: Vec<f64> = (0..k * n).map(|i| (i % 5) as f64 - 2.0).collect();
	let alpha = 1.0f64;
	let mut want = vec![0.0f64; m * n];
	let mut got = vec![0.0f64; m * n];
	// SAFETY: all buffers match the fixed column-major shapes and outlive the calls.
	unsafe {
		gemm(
			DType::F64,
			IType::U64,
			instr,
			m,
			n,
			k,
			want.as_mut_ptr().cast(),
			1,
			m as isize,
			std::ptr::null(),
			std::ptr::null(),
			DstKind::Full,
			Accum::Replace,
			a.as_ptr().cast(),
			1,
			m as isize,
			false,
			std::ptr::null(),
			0,
			b.as_ptr().cast(),
			1,
			k as isize,
			false,
			(&raw const alpha).cast(),
			1,
		);
		gemm_with(
			DType::F64,
			IType::U64,
			instr,
			m,
			n,
			k,
			got.as_mut_ptr().cast(),
			1,
			m as isize,
			std::ptr::null(),
			std::ptr::null(),
			DstKind::Full,
			Accum::Replace,
			a.as_ptr().cast(),
			1,
			m as isize,
			false,
			std::ptr::null(),
			0,
			b.as_ptr().cast(),
			1,
			k as isize,
			false,
			(&raw const alpha).cast(),
			&PanicFork(4),
		);
	}
	assert_eq!(got, want);
}

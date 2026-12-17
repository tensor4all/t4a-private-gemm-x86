//! Environment-variable path of the run-time overrides (#41): read once, malformed ignored.
//! Its own process, so setting variables before the first library call is deterministic.

#![cfg(target_arch = "x86_64")]

use private_gemm_x86::{Accum, DType, DstKind, GemmOverrides, IType, InstrSet, PackPolicy, gemm, init, last_used, overrides};

#[test]
fn environment_overrides_are_read_once_and_malformed_values_are_ignored() {
	if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
		println!("skip: no AVX2/FMA on this host");
		return;
	}
	std::env::set_var("PRIVATE_GEMM_X86_PACK_A", "always");
	std::env::set_var("PRIVATE_GEMM_X86_PACK_B", "not-a-policy");
	std::env::set_var("PRIVATE_GEMM_X86_KC", "128");
	std::env::set_var("PRIVATE_GEMM_X86_MC", "48");
	std::env::set_var("PRIVATE_GEMM_X86_NC", "48");
	std::env::set_var("PRIVATE_GEMM_X86_MF", "2");
	std::env::set_var("PRIVATE_GEMM_X86_NF", "3");
	std::env::set_var("PRIVATE_GEMM_X86_UNUSED", "x");
	init();
	assert_eq!(
		overrides(),
		GemmOverrides {
			pack_a: PackPolicy::Always,
			pack_b: PackPolicy::Auto,
			kc: Some(128),
			mc: Some(48),
			nc: Some(48),
			mf: Some(2),
			nf: Some(3),
		}
	);
	// Changing the environment after the first read does not change the override.
	std::env::set_var("PRIVATE_GEMM_X86_PACK_A", "never");
	assert_eq!(overrides().pack_a, PackPolicy::Always);

	let (m, n, k) = (64usize, 64usize, 128usize);
	let lhs: Vec<f64> = (0..m * k).map(|i| ((i * 7919) % 1009) as f64 / 1009.0 - 0.5).collect();
	let rhs: Vec<f64> = (0..k * n).map(|i| ((i * 104729) % 1013) as f64 / 1013.0 - 0.5).collect();
	let alpha = 1.25f64;
	let mut dst = vec![0.0f64; m * n];
	unsafe {
		gemm(
			DType::F64,
			IType::U64,
			InstrSet::Avx256,
			m,
			n,
			k,
			dst.as_mut_ptr().cast(),
			1,
			m as isize,
			core::ptr::null(),
			core::ptr::null(),
			DstKind::Full,
			Accum::Replace,
			lhs.as_ptr().cast(),
			1,
			m as isize,
			false,
			core::ptr::null(),
			0,
			rhs.as_ptr().cast(),
			1,
			k as isize,
			false,
			&alpha as *const f64 as *const (),
			1,
		);
	}
	let used = last_used();
	assert!(used.pack_a, "environment PACK_A=always reached the kernel");
	assert!(!used.pack_b);
	assert_eq!(used.kc, 128);
	assert_eq!((used.mc, used.nc), (48, 48));
	// serial call reports serial mf/nf; overrides() still exposes the requested parallel factors.
	assert_eq!((used.mf, used.nf), (1, 1));
}

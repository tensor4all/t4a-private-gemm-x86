//! Run-time packing and blocking overrides (#41).
//!
//! The override is process-wide, so this binary holds one test that exercises the default
//! checksum and every forced setting in sequence. The default checksums were recorded from
//! `main@f1c1946` before the override code was added; they pin the no-override path to
//! bit-for-bit identical outputs on fixed inputs.

#![cfg(target_arch = "x86_64")]

use private_gemm_x86::{Accum, DType, DstKind, Fork, GemmOverrides, IType, InstrSet, PackPolicy, gemm, gemm_stack_bytes, gemm_with, gemm_with_stack, last_used, overrides, set_overrides};

fn elem_bytes(d: DType) -> usize {
	match d {
		DType::F32 => 4,
		DType::F64 | DType::C32 => 8,
		DType::C64 => 16,
	}
}

fn values(d: DType, len: usize, seed: u64) -> Vec<u64> {
	let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
	let mut next = || {
		x ^= x << 13;
		x ^= x >> 7;
		x ^= x << 17;
		(x >> 11) as f64 / (1u64 << 52) as f64 - 1.0
	};
	let words = (len * elem_bytes(d)).div_ceil(8).max(1);
	(0..words)
		.map(|_| match d {
			DType::F64 | DType::C64 => next().to_bits(),
			DType::F32 | DType::C32 => (next() as f32).to_bits() as u64 | ((next() as f32).to_bits() as u64) << 32,
		})
		.collect()
}

fn fnv(bytes: &[u8]) -> u64 {
	let mut h = 0xcbf29ce484222325u64;
	for &b in bytes {
		h ^= b as u64;
		h = h.wrapping_mul(0x100000001b3);
	}
	h
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_raw(
	d: DType,
	instr: InstrSet,
	m: usize,
	n: usize,
	k: usize,
	lhs: *const (),
	lhs_rs: isize,
	lhs_cs: isize,
	rhs: *const (),
	rhs_rs: isize,
	rhs_cs: isize,
	dst: *mut (),
	alpha: *const (),
	threads: usize,
) {
	unsafe {
		gemm(
			d,
			IType::U64,
			instr,
			m,
			n,
			k,
			dst,
			1,
			m as isize,
			core::ptr::null(),
			core::ptr::null(),
			DstKind::Full,
			Accum::Replace,
			lhs,
			lhs_rs,
			lhs_cs,
			false,
			core::ptr::null(),
			0,
			rhs,
			rhs_rs,
			rhs_cs,
			false,
			alpha,
			threads,
		);
	}
}

fn run_f64(instr: InstrSet, m: usize, n: usize, k: usize, threads: usize) -> Vec<f64> {
	let lhs = values(DType::F64, m * k, 11);
	let rhs = values(DType::F64, k * n, 23);
	let alpha = values(DType::F64, 1, 37);
	let mut dst = vec![0.0f64; m * n];
	unsafe {
		run_raw(
			DType::F64,
			instr,
			m,
			n,
			k,
			lhs.as_ptr().cast(),
			1,
			m as isize,
			rhs.as_ptr().cast(),
			1,
			k as isize,
			dst.as_mut_ptr().cast(),
			alpha.as_ptr().cast(),
			threads,
		);
	}
	dst
}

fn reference_f64(m: usize, n: usize, k: usize) -> (Vec<f64>, f64) {
	let lhs = values(DType::F64, m * k, 11);
	let rhs = values(DType::F64, k * n, 23);
	let alpha = values(DType::F64, 1, 37);
	let a = unsafe { core::slice::from_raw_parts(lhs.as_ptr().cast::<f64>(), m * k) };
	let b = unsafe { core::slice::from_raw_parts(rhs.as_ptr().cast::<f64>(), k * n) };
	let alpha = f64::from_bits(alpha[0]);
	let mut c = vec![0.0f64; m * n];
	for j in 0..n {
		for i in 0..m {
			let mut acc = 0.0f64;
			for p in 0..k {
				acc = a[i + p * m].mul_add(b[p + j * k], acc);
			}
			c[i + j * m] = alpha * acc;
		}
	}
	(c, alpha)
}

fn check_close(got: &[f64], want: &[f64], k: usize, what: &str) {
	let scale = (k as f64).sqrt().max(1.0);
	for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
		assert!(
			(g - w).abs() <= 1e-10 * scale * (1.0 + w.abs()),
			"{what} at {i}: {g} vs {w} (diff {})",
			(g - w).abs()
		);
	}
}

fn fnv_gemm(d: DType, instr: InstrSet, m: usize, n: usize, k: usize) -> u64 {
	let lhs = values(d, m * k, 11);
	let rhs = values(d, k * n, 23);
	let alpha = values(d, 1, 37);
	let mut dst = vec![0u64; (m * n * elem_bytes(d)).div_ceil(8).max(1)];
	unsafe {
		run_raw(
			d,
			instr,
			m,
			n,
			k,
			lhs.as_ptr().cast(),
			1,
			m as isize,
			rhs.as_ptr().cast(),
			1,
			k as isize,
			dst.as_mut_ptr().cast(),
			alpha.as_ptr().cast(),
			1,
		);
	}
	let bytes = unsafe { core::slice::from_raw_parts(dst.as_ptr().cast::<u8>(), m * n * elem_bytes(d)) };
	fnv(bytes)
}

struct ScopeFork(usize);

impl Fork for ScopeFork {
	fn width(&self) -> usize {
		self.0
	}

	fn run(&self, f: &(dyn Fn(usize) + Sync)) {
		std::thread::scope(|s| {
			for j in 1..self.0 {
				s.spawn(move || f(j));
			}
			f(0);
		});
	}
}

fn set(o: GemmOverrides) {
	set_overrides(o);
	assert_eq!(overrides(), o, "override accessor must report the requested settings");
}

#[test]
fn default_is_unchanged_and_overrides_are_observable_and_accurate() {
	let avx2 = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
	if !avx2 {
		println!("skip: no AVX2/FMA on this host; override paths need at least AVX2");
		return;
	}

	// 1. Default path: exact checksums recorded from main@f1c1946 before this change.
	set_overrides(GemmOverrides::default());
	let expected = [
		(DType::F64, 32, 24, 32, 0xe5306b37b55b8325u64),
		(DType::F64, 64, 64, 64, 0x8bfd9ff85c1ec198),
		(DType::F32, 32, 24, 32, 0x90783ff046a67401),
		(DType::F32, 64, 64, 64, 0x5d5630cc5822d334),
		(DType::C32, 32, 24, 32, 0xbdde26d4aaa353cd),
		(DType::C32, 64, 64, 64, 0x7ecba0bd6a51179a),
		(DType::C64, 32, 24, 32, 0x3d984d345e26d0d7),
		(DType::C64, 64, 64, 64, 0xc0c7ab31e70034d4),
	];
	for (d, m, n, k, want) in expected {
		let got = fnv_gemm(d, InstrSet::Avx256, m, n, k);
		assert_eq!(got, want, "default path checksum changed for {d:?} {m}x{n}x{k}");
	}

	// 2. Pack A / pack B: Auto, Always and Never all agree with the scalar reference, and the
	// values actually used are observable.
	let (m, n, k) = (64usize, 64usize, 64usize);
	let (want, _) = reference_f64(m, n, k);
	let auto = run_f64(InstrSet::Avx256, m, n, k, 1);
	check_close(&auto, &want, k, "auto");
	assert_eq!(last_used().pack_a, true, "auto packs A at 64x64x64");
	assert_eq!(last_used().pack_b, false, "auto leaves B unpacked at 64x64x64");
	for pa in [PackPolicy::Auto, PackPolicy::Always, PackPolicy::Never] {
		for pb in [PackPolicy::Auto, PackPolicy::Always, PackPolicy::Never] {
			let o = GemmOverrides {
				pack_a: pa,
				pack_b: pb,
				..GemmOverrides::default()
			};
			set(o);
			let got = run_f64(InstrSet::Avx256, m, n, k, 1);
			check_close(&got, &want, k, &format!("pack_a={pa:?} pack_b={pb:?}"));
			let used = last_used();
			assert_eq!(used.pack_a, pa != PackPolicy::Never, "pack_a used for {pa:?}");
			assert_eq!(used.pack_b, pb == PackPolicy::Always, "pack_b used for {pb:?}");
			assert!(!used.pack_a_fallback);
			// Packing only copies panels; the arithmetic order is identical, so bits match auto.
			let auto_bits: Vec<u64> = auto.iter().map(|v| v.to_bits()).collect();
			let got_bits: Vec<u64> = got.iter().map(|v| v.to_bits()).collect();
			assert_eq!(got_bits, auto_bits, "pack_a={pa:?} pack_b={pb:?} differs from auto");
		}
	}

	// 3. Never on a non-unit-stride lhs falls back to packing and reports the fallback.
	set(GemmOverrides {
		pack_a: PackPolicy::Never,
		..GemmOverrides::default()
	});
	let lhs_rm = values(DType::F64, 16 * 8, 11);
	let rhs = values(DType::F64, 8 * 8, 23);
	let alpha = values(DType::F64, 1, 37);
	let mut dst_rm = vec![0.0f64; 16 * 8];
	unsafe {
		run_raw(
			DType::F64,
			InstrSet::Avx256,
			16,
			8,
			8,
			lhs_rm.as_ptr().cast(),
			8,
			1,
			rhs.as_ptr().cast(),
			1,
			8,
			dst_rm.as_mut_ptr().cast(),
			alpha.as_ptr().cast(),
			1,
		);
	}
	let used = last_used();
	assert!(used.pack_a, "non-unit stride A must fall back to packing");
	assert!(used.pack_a_fallback, "the fallback must be observable");
	let a: &[f64] = bytemuck::cast_slice(&lhs_rm);
	let b: &[f64] = bytemuck::cast_slice(&rhs);
	let scale = bytemuck::cast_slice::<_, f64>(&alpha)[0];
	let want: Vec<_> = (0..128)
		.map(|i| scale * (0..8).map(|p| a[(i % 16) * 8 + p] * b[(i / 16) * 8 + p]).sum::<f64>())
		.collect();
	check_close(&dst_rm, &want, 8, "non-unit-stride fallback");

	// 3b. Forced packing on the parallel path (MilliPar) also agrees with the reference.
	set(GemmOverrides {
		pack_a: PackPolicy::Always,
		pack_b: PackPolicy::Always,
		..GemmOverrides::default()
	});
	let lhs = values(DType::F64, 64 * 64, 11);
	let rhs = values(DType::F64, 64 * 64, 23);
	let alpha = values(DType::F64, 1, 37);
	let mut dst = vec![0.0f64; 64 * 64];
	unsafe {
		gemm_with(
			DType::F64,
			IType::U64,
			InstrSet::Avx256,
			64,
			64,
			64,
			dst.as_mut_ptr().cast(),
			1,
			64,
			core::ptr::null(),
			core::ptr::null(),
			DstKind::Full,
			Accum::Replace,
			lhs.as_ptr().cast(),
			1,
			64,
			false,
			core::ptr::null(),
			0,
			rhs.as_ptr().cast(),
			1,
			64,
			false,
			alpha.as_ptr().cast(),
			&ScopeFork(2),
		);
	}
	let (want_par, _) = reference_f64(64, 64, 64);
	check_close(&dst, &want_par, 64, "parallel pack always");
	let used = last_used();
	assert!(used.pack_a && used.pack_b);

	// 3c. Tall product: auto packs B (rowmajor path), Always and Never agree bitwise with auto,
	// including Always A with the forced rowmajor pack flag.
	let tall_m = 1_000_000usize;
	let tall_n = 8usize;
	let tall_k = 8usize;
	set(GemmOverrides::default());
	let auto_tall = run_f64(InstrSet::Avx256, tall_m, tall_n, tall_k, 1);
	let used_tall = last_used();
	if used_tall.pack_b {
		let auto_bits: Vec<u64> = auto_tall.iter().map(|v| v.to_bits()).collect();
		for (pa, pb) in [
			(PackPolicy::Auto, PackPolicy::Always),
			(PackPolicy::Auto, PackPolicy::Never),
			(PackPolicy::Always, PackPolicy::Auto),
			(PackPolicy::Never, PackPolicy::Auto),
		] {
			set(GemmOverrides {
				pack_a: pa,
				pack_b: pb,
				..GemmOverrides::default()
			});
			let got = run_f64(InstrSet::Avx256, tall_m, tall_n, tall_k, 1);
			let got_bits: Vec<u64> = got.iter().map(|v| v.to_bits()).collect();
			assert_eq!(got_bits, auto_bits, "tall pack_a={pa:?} pack_b={pb:?} differs from auto");
			let used = last_used();
			// For this tall, narrow shape auto leaves A unpacked (n=8 <= 3*nr) and packs B.
			let expect_a = pa == PackPolicy::Always;
			let expect_b = pb != PackPolicy::Never;
			assert_eq!(used.pack_a, expect_a, "tall pack_a={pa:?}");
			assert_eq!(used.pack_b, expect_b, "tall pack_b={pb:?}");
		}
	} else {
		println!("skip tall checks: 1_000_000 x 8 x 8 is not tall on this host");
	}

	// 4. Numeric blocking overrides reach the kernel and the accessor.
	set(GemmOverrides {
		kc: Some(128),
		mc: Some(48),
		nc: Some(48),
		..GemmOverrides::default()
	});
	let got = run_f64(InstrSet::Avx256, 128, 96, 300, 1);
	let (want, _) = reference_f64(128, 96, 300);
	check_close(&got, &want, 300, "kc/mc/nc overrides");
	let used = last_used();
	assert_eq!(used.kc, 128);
	assert_eq!(used.mc, 48);
	assert_eq!(used.nc, 48);
	assert!(!used.pack_a_mixed);
	assert!(!used.pack_b_mixed);
	assert_eq!((used.mf, used.nf), (1, 1));

	// 4b. The stack-size query covers the overridden blocking (kc/mc/nc) as well as pack_b.
	let len = gemm_stack_bytes(DType::F64, InstrSet::Avx256, 64, 64, 300);
	let mut stack: Vec<std::mem::MaybeUninit<u8>> = (0..len).map(|_| std::mem::MaybeUninit::uninit()).collect();
	let lhs = values(DType::F64, 64 * 300, 11);
	let rhs = values(DType::F64, 300 * 64, 23);
	let alpha = values(DType::F64, 1, 37);
	let mut dst = vec![0.0f64; 64 * 64];
	unsafe {
		gemm_with_stack(
			DType::F64,
			IType::U64,
			InstrSet::Avx256,
			64,
			64,
			300,
			dst.as_mut_ptr().cast(),
			1,
			64,
			core::ptr::null(),
			core::ptr::null(),
			DstKind::Full,
			Accum::Replace,
			lhs.as_ptr().cast(),
			1,
			64,
			false,
			core::ptr::null(),
			0,
			rhs.as_ptr().cast(),
			1,
			300,
			false,
			alpha.as_ptr().cast(),
			&mut stack,
		);
	}
	let (want_stack, _) = reference_f64(64, 64, 300);
	check_close(&dst, &want_stack, 300, "blocking overrides with gemm_with_stack");

	// 5. mf/nf overrides on the parallel path.
	set(GemmOverrides {
		mf: Some(2),
		nf: Some(3),
		..GemmOverrides::default()
	});
	let lhs = values(DType::F64, 64 * 128, 11);
	let rhs = values(DType::F64, 128 * 64, 23);
	let alpha = values(DType::F64, 1, 37);
	let mut dst = vec![0.0f64; 64 * 64];
	unsafe {
		gemm_with(
			DType::F64,
			IType::U64,
			InstrSet::Avx256,
			64,
			64,
			128,
			dst.as_mut_ptr().cast(),
			1,
			64,
			core::ptr::null(),
			core::ptr::null(),
			DstKind::Full,
			Accum::Replace,
			lhs.as_ptr().cast(),
			1,
			64,
			false,
			core::ptr::null(),
			0,
			rhs.as_ptr().cast(),
			1,
			128,
			false,
			alpha.as_ptr().cast(),
			&ScopeFork(2),
		);
	}
	let (want, _) = reference_f64(64, 64, 128);
	check_close(&dst, &want, 128, "mf/nf overrides");
	let used = last_used();
	assert_eq!((used.mf, used.nf), (2, 3));

	// 5b. Parallel calls reject mc and nc overrides explicitly.
	for (label, ov) in [
		(
			"mc",
			GemmOverrides {
				mc: Some(48),
				..GemmOverrides::default()
			},
		),
		(
			"nc",
			GemmOverrides {
				nc: Some(48),
				..GemmOverrides::default()
			},
		),
	] {
		set(ov);
		let mut dst = vec![0.0f64; 64 * 64];
		let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
			gemm_with(
				DType::F64,
				IType::U64,
				InstrSet::Avx256,
				64,
				64,
				128,
				dst.as_mut_ptr().cast(),
				1,
				64,
				core::ptr::null(),
				core::ptr::null(),
				DstKind::Full,
				Accum::Replace,
				lhs.as_ptr().cast(),
				1,
				64,
				false,
				core::ptr::null(),
				0,
				rhs.as_ptr().cast(),
				1,
				128,
				false,
				alpha.as_ptr().cast(),
				&ScopeFork(2),
			);
		}))
		.expect_err(&format!("parallel call with {label} override must panic"));
		let msg = err
			.downcast_ref::<&str>()
			.copied()
			.or_else(|| err.downcast_ref::<String>().map(String::as_str))
			.unwrap_or("");
		assert!(
			msg.contains("mc/nc overrides require serial execution"),
			"unexpected panic message for {label}: {msg:?}"
		);
	}

	// 6. Forced packing B still fits the stack-size query.
	set(GemmOverrides {
		pack_b: PackPolicy::Always,
		..GemmOverrides::default()
	});
	let len = gemm_stack_bytes(DType::F64, InstrSet::Avx256, 64, 64, 64);
	let mut stack: Vec<std::mem::MaybeUninit<u8>> = (0..len).map(|_| std::mem::MaybeUninit::uninit()).collect();
	let lhs = values(DType::F64, 64 * 64, 11);
	let rhs = values(DType::F64, 64 * 64, 23);
	let alpha = values(DType::F64, 1, 37);
	let mut dst = vec![0.0f64; 64 * 64];
	unsafe {
		gemm_with_stack(
			DType::F64,
			IType::U64,
			InstrSet::Avx256,
			64,
			64,
			64,
			dst.as_mut_ptr().cast(),
			1,
			64,
			core::ptr::null(),
			core::ptr::null(),
			DstKind::Full,
			Accum::Replace,
			lhs.as_ptr().cast(),
			1,
			64,
			false,
			core::ptr::null(),
			0,
			rhs.as_ptr().cast(),
			1,
			64,
			false,
			alpha.as_ptr().cast(),
			&mut stack,
		);
	}
	let (want, _) = reference_f64(64, 64, 64);
	check_close(&dst, &want, 64, "pack_b Always with gemm_with_stack");

	// 6b. kc < DEPTH_BLOCK above the packed-driver floor fits gemm_stack_bytes.
	set(GemmOverrides {
		kc: Some(64),
		..GemmOverrides::default()
	});
	let (m, n, k) = (512usize, 512usize, 512usize);
	let len = gemm_stack_bytes(DType::F64, InstrSet::Avx256, m, n, k);
	let mut stack: Vec<std::mem::MaybeUninit<u8>> = (0..len).map(|_| std::mem::MaybeUninit::uninit()).collect();
	let lhs = values(DType::F64, m * k, 11);
	let rhs = values(DType::F64, k * n, 23);
	let alpha = values(DType::F64, 1, 37);
	let mut dst = vec![0.0f64; m * n];
	unsafe {
		gemm_with_stack(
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
			alpha.as_ptr().cast(),
			&mut stack,
		);
	}
	assert_eq!(last_used().kc, 64);
	let want = run_f64(InstrSet::Avx256, m, n, k, 1);
	assert!(
		dst.iter().zip(&want).all(|(g, w)| g.to_bits() == w.to_bits()),
		"kc=64 512x512x512 gemm_with_stack differs from gemm"
	);

	// Leave the process-wide default restored for any test harness reusing this binary.
	set_overrides(GemmOverrides::default());
}

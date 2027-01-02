#![cfg(all(target_os = "linux", feature = "rayon", feature = "bench-internals"))]

use private_gemm_x86::bench_internals::{reset_strip_claim_uses, strip_claim_uses};
use private_gemm_x86::{Accum, DType, DstKind, IType, InstrSet, gemm};
use std::{ptr::null, time::Instant};

fn minflt() -> i64 {
	unsafe {
		let mut usage = std::mem::zeroed::<libc::rusage>();
		assert_eq!(libc::getrusage(libc::RUSAGE_SELF, &mut usage), 0);
		usage.ru_minflt as i64
	}
}


/// The default strip rule (#13, #71): a wide output enters the strip path at a small depth
/// block and above depth 64; square and tall outputs keep the old small-depth strip path
/// (depth <= 64) and stay on the per-job queue above depth 64.
#[test]
fn strip_claim_wide_all_depths_non_wide_small_depth() {
	if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
		eprintln!("avx2/fma unavailable; the 256-bit path cannot run here");
		return;
	}
	let run = |m: usize, n: usize, k: usize, threads: usize| {
		let a: Vec<f64> = (0..m * k).map(|i| (i % 97) as f64 / 97.0).collect();
		let b: Vec<f64> = (0..n * k).map(|i| (i % 89) as f64 / 89.0).collect();
		let mut c = vec![0.0_f64; m * n];
		let alpha = 1.0_f64;
		reset_strip_claim_uses();
		unsafe {
			gemm(
				DType::F64,
				IType::U64,
				InstrSet::Avx256,
				m,
				n,
				k,
				c.as_mut_ptr().cast(),
				1,
				m as isize,
				null(),
				null(),
				DstKind::Full,
				Accum::Replace,
				a.as_ptr().cast(),
				1,
				m as isize,
				false,
				null(),
				0,
				b.as_ptr().cast(),
				1,
				k as isize,
				false,
				(&alpha as *const f64).cast(),
				threads,
			);
		}
		strip_claim_uses()
	};
	// Shapes chosen so that strips alone would admit them: 16 strips at 4 threads = 4/member.
	// Non-wide shapes keep the old depth <= 64 rule (2 strips/member); at depth 65 they stay
	// per-job.
	let cases = [("square", 512, 512, true, false), ("tall", 1024, 512, true, false), ("wide", 128, 4096, true, true)];
	for (name, m, n, expect_small, expect_deep) in cases {
		for k in [32, 65] {
			let uses = run(m, n, k, 4);
			let expect = if k <= 64 { expect_small } else { expect_deep };
			assert_eq!(uses > 0, expect, "{name} {m}x{n}x{k} at 4T: strip_claim_uses={uses}");
		}
	}
}

// Opt-in because this uses 1 GB and the failure depends on simultaneous workers.
#[test]
#[ignore]
fn first_touch() {
	let arg = |name: &str, default: usize| std::env::var(name).map_or(default, |v| v.parse().unwrap());
	let (m, n, k, threads) = (arg("M", 500), arg("N", 250000), arg("K", 65), arg("THREADS", 8));
	let touched = std::env::var_os("TOUCHED").is_some();
	let populate = std::env::var_os("POPULATE").is_some();
	let a: Vec<_> = (0..m * k).map(|i| (i % 97) as f64 / 97.0).collect();
	let b: Vec<_> = (0..n * k).map(|i| (i % 89) as f64 / 89.0).collect();
	let alpha = 1.0_f64;
	let bytes = m * n * 8;
	unsafe {
		let c = libc::mmap(
			std::ptr::null_mut(),
			bytes,
			libc::PROT_READ | libc::PROT_WRITE,
			libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
			-1,
			0,
		);
		assert_ne!(c, libc::MAP_FAILED);
		assert_eq!(libc::madvise(c, bytes, libc::MADV_NOHUGEPAGE), 0);
		let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
		let run = |c, m: usize, n: usize| {
			gemm(
				DType::F64,
				IType::U64,
				InstrSet::Avx256,
				m,
				n,
				k,
				c,
				1,
				m as isize,
				null(),
				null(),
				DstKind::Full,
				Accum::Replace,
				a.as_ptr().cast(),
				1,
				m as isize,
				false,
				null(),
				0,
				b.as_ptr().cast(),
				1,
				k as isize,
				false,
				(&alpha as *const f64).cast(),
				threads,
			);
		};
		if touched {
			std::ptr::write_bytes(c.cast::<u8>(), 0, bytes);
		}
		let mut times = Vec::new();
		let mut faults = 0;
		for _ in 0..arg("REPS", 1) {
			if !touched {
				assert_eq!(libc::madvise(c, bytes, libc::MADV_DONTNEED), 0);
			}
			let before = minflt();
			let start = Instant::now();
			if populate {
				assert_eq!(libc::madvise(c, bytes, libc::MADV_POPULATE_WRITE), 0);
			}
			run(c.cast(), m, n);
			times.push(start.elapsed().as_secs_f64() * 1000.0);
			faults = faults.max(minflt() - before);
		}
		times.sort_by(f64::total_cmp);
		let bits = std::slice::from_raw_parts(c.cast::<u64>(), m * n)
			.iter()
			.fold(0u64, |h, &x| h.rotate_left(7).wrapping_add(x));
		assert_eq!(libc::munmap(c, bytes), 0);
		let pages = bytes.div_ceil(page);
		println!(
			"{m}x{n}x{k} {threads}T touched={touched} median_ms={:.2} faults={faults} pages={pages} digest={bits:016x}",
			times[times.len() / 2]
		);
		if std::env::var_os("CHECK_FAULTS").is_some() {
			assert!(
				!touched && faults <= (pages * 5 / 4) as i64,
				"more than 1.25 minor faults per output page"
			);
		}
	}
}

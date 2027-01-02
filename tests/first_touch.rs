#![cfg(all(target_os = "linux", feature = "rayon"))]

#[cfg(feature = "bench-internals")]
use private_gemm_x86::bench_internals::{reset_strip_claim_uses, strip_claim_uses};
use private_gemm_x86::{Accum, DType, DstKind, IType, InstrSet, gemm};
use std::{ptr::null, time::Instant};

fn avx256_available() -> bool {
	if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
		eprintln!("avx2/fma unavailable; the 256-bit path cannot run here");
		return false;
	}
	true
}

fn minflt() -> i64 {
	unsafe {
		let mut usage = std::mem::zeroed::<libc::rusage>();
		assert_eq!(libc::getrusage(libc::RUSAGE_SELF, &mut usage), 0);
		usage.ru_minflt as i64
	}
}

/// The default strip rule (#13, #71): at depth <= 64 every orientation enters the strip path
/// when the domain's job range has at least two strips per member; above depth 64 only wide
/// outputs do, and only with at least four strips per member.
#[cfg(feature = "bench-internals")]
#[test]
fn strip_claim_wide_all_depths_non_wide_small_depth() {
	if !avx256_available() {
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
	// At 4 threads and 32-column strips: 16 strips is 4/member (above depth 64 needs 4/member);
	// 8 strips is exactly 2/member and 15 strips is one short of 4/member, so only the depth <= 64
	// rule admits them.
	let cases = [
		("square", 512, 512, true, false),
		("tall", 1024, 512, true, false),
		("wide", 128, 4096, true, true),
		("wide_2_per_member", 128, 256, true, false),
		("wide_below_4_per_member", 128, 480, true, false),
	];
	for (name, m, n, expect_small, expect_deep) in cases {
		for k in [32, 65] {
			let uses = run(m, n, k, 4);
			let expect = if k <= 64 { expect_small } else { expect_deep };
			assert_eq!(uses > 0, expect, "{name} {m}x{n}x{k} at 4T: strip_claim_uses={uses}");
		}
	}
}

/// Regression for #71: on a fresh wide output the default strip claim must not fault the output
/// more than once per page. The old per-job queue faults each page once per job in a strip.
/// Not ignored: CI runs it with `--test-threads=1` because `RUSAGE_SELF` is process-wide.
#[test]
fn wide_fresh_output_minor_faults() {
	if !avx256_available() {
		return;
	}
	let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(4);
	if threads < 2 {
		eprintln!("fewer than 2 CPUs; the strip claim needs parallel participants");
		return;
	}
	let (m, n, k) = (500usize, 16384usize, 65usize);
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
		let run = |c: *mut libc::c_void| {
			gemm(
				DType::F64,
				IType::U64,
				InstrSet::Avx256,
				m,
				n,
				k,
				c.cast(),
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
		// Warm up the thread pool, packing buffers, and dispatch paths before counting faults.
		run(c);
		assert_eq!(libc::madvise(c, bytes, libc::MADV_DONTNEED), 0);
		let before = minflt();
		run(c);
		let faults = minflt() - before;
		assert_eq!(libc::munmap(c, bytes), 0);
		let pages = bytes.div_ceil(page);
		println!("{m}x{n}x{k} {threads}T fresh faults={faults} pages={pages}");
		assert!(
			faults <= (pages * 5 / 4) as i64,
			"more than 1.25 minor faults per output page: {faults} faults for {pages} pages"
		);
	}
}

// Opt-in because this uses 1 GB and the failure depends on simultaneous workers.
#[test]
#[ignore]
fn first_touch() {
	if !avx256_available() {
		return;
	}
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
		let check_faults = std::env::var("CHECK_FAULTS").map_or(true, |v| v != "0");
		if !touched && check_faults {
			assert!(faults <= (pages * 5 / 4) as i64, "more than 1.25 minor faults per output page");
		}
	}
}

//! Fixed-input layout and size tests for the feature-gated RHS packing probe (`--features bench-probe`).
//!
//! Asserts exact packed bytes and written byte count only; never asserts on elapsed timings.
#![cfg(feature = "bench-probe")]

use private_gemm_x86::{DType, bench_probe};

fn expected_packed<T: Copy>(k: usize, n: usize, nr: usize, get: impl Fn(usize, usize) -> T) -> Vec<T> {
	let mut out = Vec::with_capacity(k * n);
	let mut col = 0;
	while col < n {
		let w = (n - col).min(nr);
		for i in 0..k {
			for j in 0..w {
				out.push(get(i, col + j));
			}
		}
		col += w;
	}
	out
}

#[test]
fn pack_b_f64_colmajor_strided_and_tail() {
	let (k, n, nr, ldb) = (5usize, 6usize, 4usize, 7usize);
	let mut src = vec![-999.0_f64; ldb * n];
	for j in 0..n {
		for i in 0..k {
			src[i + j * ldb] = (i * 100 + j + 1) as f64 + 0.25;
		}
	}
	let sentinel = f64::from_bits(0xDEAD_BEEF_CAFE_BABE);
	let mut dst = vec![sentinel; k * n + 4];

	let (elapsed, bytes) = unsafe { bench_probe::pack_b(DType::F64, k, n, nr, dst.as_mut_ptr().cast(), src.as_ptr().cast(), 1, ldb as isize) };
	println!("bench_probe::pack_b F64 ({k}x{n}, nr={nr}): elapsed={elapsed:?}, bytes={bytes}");

	assert_eq!(bytes, k * n * size_of::<f64>());
	let want = expected_packed(k, n, nr, |i, j| src[i + j * ldb]);
	for idx in 0..k * n {
		assert_eq!(dst[idx].to_bits(), want[idx].to_bits(), "mismatch at packed index {idx}");
	}
	assert!(dst[k * n..].iter().all(|x| x.to_bits() == sentinel.to_bits()), "sentinel tail overwritten");
}

#[test]
fn pack_b_f64_rowmajor_and_nr8() {
	let (k, n, nr) = (3usize, 10usize, 8usize);
	let mut src = vec![0.0_f64; k * n];
	for i in 0..k {
		for j in 0..n {
			src[i * n + j] = (i * 1000 + j) as f64 - 12.5;
		}
	}
	let sentinel = f64::from_bits(0x1122_3344_5566_7788);
	let mut dst = vec![sentinel; k * n + 3];

	let (elapsed, bytes) = unsafe { bench_probe::pack_b(DType::F64, k, n, nr, dst.as_mut_ptr().cast(), src.as_ptr().cast(), n as isize, 1) };
	println!("bench_probe::pack_b F64 rowmajor ({k}x{n}, nr={nr}): elapsed={elapsed:?}, bytes={bytes}");

	assert_eq!(bytes, k * n * size_of::<f64>());
	let want = expected_packed(k, n, nr, |i, j| src[i * n + j]);
	for idx in 0..k * n {
		assert_eq!(dst[idx].to_bits(), want[idx].to_bits(), "mismatch at packed index {idx}");
	}
	assert!(dst[k * n..].iter().all(|x| x.to_bits() == sentinel.to_bits()), "sentinel tail overwritten");
}

#[test]
fn pack_b_f32_c32_c64_exact_layout() {
	let (k, n, nr) = (4usize, 7usize, 4usize);

	// F32 (4 bytes)
	let src_f32: Vec<f32> = (0..k * n).map(|x| (x as f32) * 0.5 - 3.0).collect();
	let mut dst_f32 = vec![f32::from_bits(0x7FC0_1234); k * n + 2];
	let (_, bytes_f32) = unsafe { bench_probe::pack_b(DType::F32, k, n, nr, dst_f32.as_mut_ptr().cast(), src_f32.as_ptr().cast(), 1, k as isize) };
	assert_eq!(bytes_f32, k * n * 4);
	let want_f32 = expected_packed(k, n, nr, |i, j| src_f32[i + j * k]);
	for idx in 0..k * n {
		assert_eq!(dst_f32[idx].to_bits(), want_f32[idx].to_bits());
	}
	assert!(dst_f32[k * n..].iter().all(|x| x.to_bits() == 0x7FC0_1234));

	// C32 (8 bytes = [f32; 2])
	let src_c32: Vec<[f32; 2]> = (0..k * n).map(|x| [x as f32, -(x as f32) - 0.5]).collect();
	let sentinel_c32 = [f32::from_bits(0x7FC0_ABCD), f32::from_bits(0x7FC0_DCBA)];
	let mut dst_c32 = vec![sentinel_c32; k * n + 2];
	let (_, bytes_c32) = unsafe { bench_probe::pack_b(DType::C32, k, n, nr, dst_c32.as_mut_ptr().cast(), src_c32.as_ptr().cast(), 1, k as isize) };
	assert_eq!(bytes_c32, k * n * 8);
	let want_c32 = expected_packed(k, n, nr, |i, j| src_c32[i + j * k]);
	for idx in 0..k * n {
		assert_eq!(dst_c32[idx][0].to_bits(), want_c32[idx][0].to_bits());
		assert_eq!(dst_c32[idx][1].to_bits(), want_c32[idx][1].to_bits());
	}
	assert!(dst_c32[k * n..].iter().all(|x| x[0].to_bits() == sentinel_c32[0].to_bits() && x[1].to_bits() == sentinel_c32[1].to_bits()));

	// C64 (16 bytes = [f64; 2])
	let src_c64: Vec<[f64; 2]> = (0..k * n).map(|x| [x as f64 + 0.125, -(x as f64) - 0.75]).collect();
	let sentinel_c64 = [f64::from_bits(0xDEAD_0001_0002_0003), f64::from_bits(0xBEEF_0004_0005_0006)];
	let mut dst_c64 = vec![sentinel_c64; k * n + 2];
	let (_, bytes_c64) = unsafe { bench_probe::pack_b(DType::C64, k, n, nr, dst_c64.as_mut_ptr().cast(), src_c64.as_ptr().cast(), 1, k as isize) };
	assert_eq!(bytes_c64, k * n * 16);
	let want_c64 = expected_packed(k, n, nr, |i, j| src_c64[i + j * k]);
	for idx in 0..k * n {
		assert_eq!(dst_c64[idx][0].to_bits(), want_c64[idx][0].to_bits());
		assert_eq!(dst_c64[idx][1].to_bits(), want_c64[idx][1].to_bits());
	}
	assert!(dst_c64[k * n..].iter().all(|x| x[0].to_bits() == sentinel_c64[0].to_bits() && x[1].to_bits() == sentinel_c64[1].to_bits()));
}

#[test]
fn pack_b_zero_extent_writes_nothing() {
	let src = [1.0_f64; 8];
	let sentinel = f64::from_bits(0xCAFE_0123_4567_89AB);
	let mut dst = [sentinel; 8];

	for (k, n) in [(0, 4), (4, 0), (0, 0)] {
		let (_, bytes) = unsafe { bench_probe::pack_b(DType::F64, k, n, 4, dst.as_mut_ptr().cast(), src.as_ptr().cast(), 1, k as isize) };
		assert_eq!(bytes, 0);
		assert!(dst.iter().all(|x| x.to_bits() == sentinel.to_bits()));
	}
}

#[test]
#[should_panic(expected = "nr must be positive")]
fn pack_b_rejects_zero_nr() {
	let src = [1.0_f64; 4];
	let mut dst = [0.0_f64; 4];
	unsafe {
		bench_probe::pack_b(DType::F64, 2, 2, 0, dst.as_mut_ptr().cast(), src.as_ptr().cast(), 1, 2);
	}
}

#[test]
#[should_panic(expected = "must not alias")]
fn pack_b_rejects_aliasing_buffers() {
	let mut buf = [1.0_f64; 4];
	unsafe {
		bench_probe::pack_b(DType::F64, 2, 2, 4, buf.as_mut_ptr().cast(), buf.as_ptr().cast(), 1, 2);
	}
}

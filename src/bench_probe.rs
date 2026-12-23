//! Benchmark-only probe for the RHS (`pack_b`) packing path (`--features bench-probe`).
//!
//! Exists for external timing only and is not a performance contract or part of the public API.

use std::time::{Duration, Instant};

use crate::DType;

/// Pack one `(k, n)` RHS (`B`) panel into a caller-provided buffer using the crate's own
/// `pack_rhs` implementation, returning `(elapsed, bytes_written)`.
///
/// Exists for external timing only and is not a performance contract.
///
/// Columns are packed in strips of width `nr` (with a trailing strip of width `n % nr` when `n` is
/// not a multiple of `nr`), matching the layout the general driver passes to `pack_rhs` (`nr = 4`
/// for AVX2 and for AVX-512 `F32`/`C32`/`C64` or `F64` with `nrows > 48`; `nr = 8` for AVX-512
/// `F64` with `nrows <= 48`). `rhs_rs` and `rhs_cs` are element strides (row stride along `k`,
/// column stride along `n`).
///
/// # Panics
///
/// Panics if `nr == 0`, if the panel byte size or byte strides overflow, or (when `k > 0 && n > 0`)
/// if `src` or `dst` is null or `src == dst`.
///
/// # Safety
///
/// When `k > 0 && n > 0`:
/// - `src` must be valid for reads of every element `(i, j)` with `0 <= i < k` and `0 <= j < n` at
///   element offset `i * rhs_rs + j * rhs_cs`, and aligned to `4` bytes for `F32`/`F64`/`C32` or
///   `8` bytes for `C64`.
/// - `dst` must be valid for writes of `k * n` elements of `dtype` (`k * n * sizeof` bytes),
///   aligned as above, and disjoint from `src`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn pack_b(
	dtype: DType,
	k: usize,
	n: usize,
	nr: usize,
	dst: *mut (),
	src: *const (),
	rhs_rs: isize,
	rhs_cs: isize,
) -> (Duration, usize) {
	let (sizeof, _) = crate::dtype_layout(dtype);
	assert!(nr > 0, "bench_probe::pack_b: nr must be positive");
	let bytes = k
		.checked_mul(n)
		.and_then(|elems| elems.checked_mul(sizeof))
		.expect("bench_probe::pack_b: panel byte size overflow");
	if bytes == 0 {
		return (Duration::ZERO, 0);
	}
	assert!(!src.is_null(), "bench_probe::pack_b: src must be non-null");
	assert!(!dst.is_null(), "bench_probe::pack_b: dst must be non-null");
	assert!(!core::ptr::eq(src, dst), "bench_probe::pack_b: src and dst must not alias");

	let rs_bytes = rhs_rs.checked_mul(sizeof as isize).expect("bench_probe::pack_b: rhs_rs overflow");
	let cs_bytes = rhs_cs.checked_mul(sizeof as isize).expect("bench_probe::pack_b: rhs_cs overflow");
	isize::try_from(k - 1)
		.ok()
		.and_then(|last| last.checked_mul(rs_bytes))
		.expect("bench_probe::pack_b: rhs_rs * (k - 1) overflow");
	isize::try_from(n - 1)
		.ok()
		.and_then(|last| last.checked_mul(cs_bytes))
		.expect("bench_probe::pack_b: rhs_cs * (n - 1) overflow");

	let start = Instant::now();
	let mut col = 0;
	while col < n {
		let col_chunk = (n - col).min(nr);
		// SAFETY: Caller guarantees `src` is readable over `(k, n)` with element strides
		// `(rhs_rs, rhs_cs)` and `dst` is disjoint, writable, and aligned for `k * n` elements.
		unsafe {
			crate::pack_rhs(
				dst.byte_add(col * k * sizeof),
				src.wrapping_byte_offset(col as isize * cs_bytes),
				k,
				col_chunk,
				rs_bytes,
				cs_bytes,
				sizeof,
			);
		}
		col += col_chunk;
	}
	core::hint::black_box(dst);
	let elapsed = start.elapsed();
	(elapsed, bytes)
}

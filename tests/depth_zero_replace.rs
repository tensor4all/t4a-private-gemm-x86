//! #50: a `depth == 0` product must store what a zero-length contraction implies.
//!
//! `Accum::Replace` (`beta` 0) stores `alpha * 0`, i.e. the zeros of the destination, over
//! exactly the entries the `depth > 0` epilogue stores: the same strides, the same triangular
//! `DstKind`, and the same row/column index arrays, with nothing written outside. `Accum::Add`
//! stays a no-op. The borrowed job tables and the destination's guard elements keep their
//! values, so neither the store nor the driver writes out of bounds.
//!
//! Every instruction set the host has is exercised, and every dtype the crate supports.

#![cfg(all(target_arch = "x86_64", feature = "rayon"))]

use private_gemm_x86::{Accum, DType, DstKind, Fork, IType, InstrSet, MilliScratch, gemm_with_scratch};

/// The destination's logical shape in every case: an 8x8 block.
const N: usize = 8;

/// Value of every element the call must leave alone.
const SENTINEL: f64 = 7.5;

/// Guard byte around the borrowed job tables.
const GUARD: u8 = 0x5A;
const GUARD_RUN: [u8; 64] = [GUARD; 64];

/// Runs `f(0)`, `f(1)`, ... on the calling thread: a correct fork-join, no concurrency needed
/// to pin the store.
struct SeqFork(usize);

impl Fork for SeqFork {
	fn width(&self) -> usize {
		self.0
	}

	fn run(&self, f: &(dyn Fn(usize) + Sync)) {
		(0..self.0).for_each(f);
	}
}

fn instrs() -> Vec<InstrSet> {
	let mut v = vec![InstrSet::Avx256];
	if is_x86_feature_detected!("avx512f") {
		v.push(InstrSet::Avx512);
	}
	v
}

/// The destination element types, with the crate's `DType` and the two predicates the checks
/// need. `is_zero` compares bits, so it rejects anything the kernel did not actually store.
trait Elem: Copy + PartialEq + core::fmt::Debug {
	const DTYPE: DType;
	fn sentinel() -> Self;
	fn is_sentinel(self) -> bool;
	fn is_zero(self) -> bool;
}

macro_rules! scalar {
	($ty:ty, $dtype:expr) => {
		impl Elem for $ty {
			const DTYPE: DType = $dtype;

			fn sentinel() -> Self {
				SENTINEL as $ty
			}

			fn is_sentinel(self) -> bool {
				self == SENTINEL as $ty
			}

			fn is_zero(self) -> bool {
				self.to_bits() == 0
			}
		}
	};
}

macro_rules! pair {
	($scalar:ty, $dtype:expr) => {
		impl Elem for [$scalar; 2] {
			const DTYPE: DType = $dtype;

			fn sentinel() -> Self {
				[SENTINEL as $scalar; 2]
			}

			fn is_sentinel(self) -> bool {
				self == [SENTINEL as $scalar; 2]
			}

			fn is_zero(self) -> bool {
				self[0].to_bits() == 0 && self[1].to_bits() == 0
			}
		}
	};
}

scalar!(f32, DType::F32);
scalar!(f64, DType::F64);
pair!(f32, DType::C32);
pair!(f64, DType::C64);

/// Whether the epilogue stores `(i, j)` for `kind`: the same triangle the `depth > 0` tests pin.
fn stored(kind: DstKind, i: usize, j: usize) -> bool {
	match kind {
		DstKind::Full => true,
		DstKind::Lower => i >= j,
		DstKind::Upper => i <= j,
	}
}

/// One `gemm_with_scratch` call with `depth == 0` and guarded job tables, over a destination
/// buffer whose first and last elements are guards.
///
/// `buf[1 + i * rs + j * cs]` is entry `(i, j)`, in elements; the strides are deliberately
/// non-contiguous and appear in both orders (row-major makes the kernel swap the two
/// dimensions and flip the triangular kind internally).
#[allow(clippy::too_many_arguments)]
fn call<E: Elem>(
	gamma: Accum,
	instr: InstrSet,
	(rs, cs): (usize, usize),
	kind: DstKind,
	row_idx: *const (),
	col_idx: *const (),
	itype: IType,
	nrows: usize,
	ncols: usize,
	buf: &mut [E],
) {
	let need = MilliScratch::required(nrows, ncols);
	let mut raw = vec![GUARD; need + 128];
	let tables = &mut raw[64..64 + need];

	let alpha = E::sentinel();
	let lhs = vec![E::sentinel(); nrows.max(1)];
	let rhs = vec![E::sentinel(); ncols.max(1)];

	// SAFETY: `buf` has `1 + (nrows - 1) * rs + (ncols - 1) * cs` entries between its guards, so
	// every entry the contract covers is in bounds; `nrows`/`ncols` are at least 1; the
	// operands are never read at `depth == 0` and are valid for the zero-length ranges anyway;
	// `tables` holds `MilliScratch::required(nrows, ncols)` bytes.
	unsafe {
		gemm_with_scratch(
			E::DTYPE,
			itype,
			instr,
			nrows,
			ncols,
			0,
			buf.as_mut_ptr().add(1) as *mut (),
			rs as isize,
			cs as isize,
			row_idx,
			col_idx,
			kind,
			gamma,
			lhs.as_ptr() as *const (),
			1,
			1,
			false,
			core::ptr::null(),
			1,
			rhs.as_ptr() as *const (),
			1,
			1,
			false,
			&alpha as *const E as *const (),
			&SeqFork(1),
			MilliScratch::new(tables),
		);
	}

	assert_eq!(&raw[..64], &GUARD_RUN[..], "the job tables were written below their slice");
	assert_eq!(&raw[64 + need..], &GUARD_RUN[..], "the job tables were written above their slice");
}

fn buffer_len(rs: usize, cs: usize) -> usize {
	3 + (N - 1) * rs + (N - 1) * cs
}

/// Depth 0 with `Accum::Replace` stores the zeros of the destination, for every dtype, every
/// instruction set the host has, both stride orders and every `DstKind`; `Accum::Add` stores
/// nothing.
fn check<E: Elem>(gamma: Accum) {
	for instr in instrs() {
		for (rs, cs) in [(2, 19), (19, 2)] {
			for kind in [DstKind::Full, DstKind::Lower, DstKind::Upper] {
				let mut buf = vec![E::sentinel(); buffer_len(rs, cs)];
				call(
					gamma,
					instr,
					(rs, cs),
					kind,
					core::ptr::null(),
					core::ptr::null(),
					IType::U64,
					N,
					N,
					&mut buf,
				);

				for j in 0..N {
					for i in 0..N {
						let at = 1 + i * rs + j * cs;
						let got = buf[at];
						if gamma == Accum::Replace && stored(kind, i, j) {
							assert!(got.is_zero(), "{instr:?} {rs}/{cs} {kind:?} ({i}, {j}) is {got:?}");
						} else {
							assert!(got.is_sentinel(), "{instr:?} {rs}/{cs} {kind:?} ({i}, {j}) is {got:?}");
						}
					}
				}
				assert!(buf[0].is_sentinel(), "{instr:?} the guard below the destination was written");
				assert!(
					buf[buf.len() - 1].is_sentinel(),
					"{instr:?} {rs}/{cs} {kind:?} the guard above the destination was written"
				);
			}
		}
	}
}

#[test]
fn depth_zero_replace_stores_the_zeros() {
	check::<f32>(Accum::Replace);
	check::<f64>(Accum::Replace);
	check::<[f32; 2]>(Accum::Replace);
	check::<[f64; 2]>(Accum::Replace);
}

#[test]
fn depth_zero_add_is_a_no_op() {
	check::<f32>(Accum::Add);
	check::<f64>(Accum::Add);
	check::<[f32; 2]>(Accum::Add);
	check::<[f64; 2]>(Accum::Add);
}

/// The row/column index arrays are honoured: only the entries they address are stored, for both
/// index widths, and every other element of the (larger) destination keeps its value.
#[test]
fn depth_zero_replace_honours_the_index_arrays() {
	const ROWS: usize = 15;
	const COLS: usize = 22;

	fn run(row_idx: &[u32], col_idx: &[u32], row_idx64: &[u64], col_idx64: &[u64], itype: IType) {
		// Row `i` maps to row `2 * i`, column `j` to column `3 * j`: a strided subset of the
		// buffer, so a store that ignored the arrays would show up in the gaps.
		for instr in instrs() {
			let len = 3 + (ROWS - 1) + (COLS - 1) * ROWS;
			let mut buf = vec![SENTINEL; len];
			let (row_idx, col_idx) = match itype {
				IType::U32 => (row_idx.as_ptr() as *const (), col_idx.as_ptr() as *const ()),
				IType::U64 => (row_idx64.as_ptr() as *const (), col_idx64.as_ptr() as *const ()),
			};
			call(Accum::Replace, instr, (1, ROWS), DstKind::Full, row_idx, col_idx, itype, N, N, &mut buf);

			for col in 0..COLS {
				for row in 0..ROWS {
					let got = buf[1 + row + col * ROWS];
					let addressed = row % 2 == 0 && col % 3 == 0 && row / 2 < N && col / 3 < N;
					if addressed {
						assert_eq!(got, 0.0, "{instr:?} {itype:?} the entry at ({row}, {col}) is {got}");
					} else {
						assert_eq!(got, SENTINEL, "{instr:?} {itype:?} the entry at ({row}, {col}) is {got}");
					}
				}
			}
			assert_eq!(buf[0], SENTINEL, "{instr:?} {itype:?} the guard below the destination was written");
			assert_eq!(buf[len - 1], SENTINEL, "{instr:?} {itype:?} the guard above the destination was written");
		}
	}

	let rows: Vec<u32> = (0..N as u32).map(|i| 2 * i).collect();
	let cols: Vec<u32> = (0..N as u32).map(|j| 3 * j).collect();
	let rows64: Vec<u64> = rows.iter().map(|&i| i as u64).collect();
	let cols64: Vec<u64> = cols.iter().map(|&j| j as u64).collect();
	for itype in [IType::U32, IType::U64] {
		run(&rows, &cols, &rows64, &cols64, itype);
	}
}

/// A non-square destination: the triangle is clipped at `nrows`, not at the column count, in both
/// stride orders (the row-major one makes the kernel swap the dimensions internally).
fn check_nonsquare(gamma: Accum) {
	const NR: usize = 5;
	const NC: usize = 9;

	for instr in instrs() {
		for (rs, cs) in [(2, 11), (11, 2)] {
			for kind in [DstKind::Full, DstKind::Lower, DstKind::Upper] {
				let mut buf = vec![SENTINEL; 3 + (NR - 1) * rs + (NC - 1) * cs];
				call(
					gamma,
					instr,
					(rs, cs),
					kind,
					core::ptr::null(),
					core::ptr::null(),
					IType::U64,
					NR,
					NC,
					&mut buf,
				);

				for j in 0..NC {
					for i in 0..NR {
						let got = buf[1 + i * rs + j * cs];
						if gamma == Accum::Replace && stored(kind, i, j) {
							assert_eq!(got, 0.0, "{instr:?} {rs}/{cs} {kind:?} ({i}, {j}) is {got}");
						} else {
							assert_eq!(got, SENTINEL, "{instr:?} {rs}/{cs} {kind:?} ({i}, {j}) is {got}");
						}
					}
				}
				assert_eq!(buf[0], SENTINEL, "{instr:?} {rs}/{cs} {kind:?} the guard below was written");
				assert_eq!(buf[buf.len() - 1], SENTINEL, "{instr:?} {rs}/{cs} {kind:?} the guard above was written");
			}
		}
	}
}

#[test]
fn depth_zero_nonsquare_matches_the_epilogue() {
	check_nonsquare(Accum::Replace);
	check_nonsquare(Accum::Add);
}

/// The index arrays are independent: a null `col_idx` must not stop a set `row_idx` from mapping,
/// and the entries it addresses are the only ones stored.
#[test]
fn depth_zero_replace_honours_a_one_sided_index_array() {
	const ROWS: usize = 15;

	let idx: Vec<u32> = (0..N as u32).map(|i| 2 * i).collect();
	for instr in instrs() {
		let len = 3 + (ROWS - 1) + (N - 1) * ROWS;
		let mut buf = vec![SENTINEL; len];
		call(
			Accum::Replace,
			instr,
			(1, ROWS),
			DstKind::Full,
			idx.as_ptr() as *const (),
			core::ptr::null(),
			IType::U32,
			N,
			N,
			&mut buf,
		);

		for col in 0..N {
			for row in 0..ROWS {
				let got = buf[1 + row + col * ROWS];
				if row % 2 == 0 && row / 2 < N {
					assert_eq!(got, 0.0, "{instr:?} the entry at ({row}, {col}) is {got}");
				} else {
					assert_eq!(got, SENTINEL, "{instr:?} the entry at ({row}, {col}) is {got}");
				}
			}
		}
		assert_eq!(buf[0], SENTINEL, "{instr:?} the guard below was written");
		assert_eq!(buf[len - 1], SENTINEL, "{instr:?} the guard above was written");
	}
}

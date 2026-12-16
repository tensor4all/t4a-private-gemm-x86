//! `gemm_with_packing` and `gemm_packing_bytes` (#37):
//! - single-domain results match `gemm_with_scratch` bit-for-bit across all 4 dtypes and both ISAs;
//! - two- and three-domain partitions isolate each domain's packing slab (checked deterministically
//!   page-by-page for writes, and with post-domain NaN poisoning for reads) and preserve results;
//! - uninitialised caller storage (pre-filled with poison bytes) works without zero-fill, and
//!   canary guard bytes around every slab and scratch buffer stay intact;
//! - shape-dependent sizing (`gemm_stack_bytes`, `gemm_packing_bytes`) stays well under one L3
//!   for small shapes like `64 x 64 x 64` while keeping L3-bounded blocking for large shapes;
//! - invalid domain partitions and short slabs panic before writing `dst`.

#![cfg(all(target_arch = "x86_64", feature = "rayon"))]

use std::cell::RefCell;
use std::mem::MaybeUninit;

use private_gemm_x86::{
	Accum, DType, DstKind, Fork, IType, InstrSet, MilliScratch, PackDomain, gemm, gemm_packing_bytes, gemm_stack_bytes, gemm_with_packing,
	gemm_with_scratch,
};

const CANARY_LEN: usize = 4096;
const CANARY_BYTE: u8 = 0xA7;
const PAGE_BYTES: usize = 4096;

/// Runs `f(0)`, `f(1)`, ... on the calling thread.
struct SeqFork(usize);

impl Fork for SeqFork {
	fn width(&self) -> usize {
		self.0
	}
	fn run(&self, f: &(dyn Fn(usize) + Sync)) {
		(0..self.0).for_each(f);
	}
}

/// Participant 0 is the caller, the others are scoped threads started per `run`.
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

/// A buffer wrapped with leading and trailing canary regions and filled with non-zero poison bytes.
struct GuardedSlab {
	buf: Vec<u8>,
	payload_len: usize,
}

impl GuardedSlab {
	fn new(payload_len: usize, poison: u8) -> Self {
		let mut buf = vec![poison; payload_len + 2 * CANARY_LEN];
		buf[..CANARY_LEN].fill(CANARY_BYTE);
		buf[CANARY_LEN + payload_len..].fill(CANARY_BYTE);
		Self { buf, payload_len }
	}

	fn payload_uninit_mut(&mut self) -> &mut [MaybeUninit<u8>] {
		let slice = &mut self.buf[CANARY_LEN..CANARY_LEN + self.payload_len];
		// SAFETY: `MaybeUninit<u8>` has the same size and alignment as `u8`, and the kernel only
		// writes initialised bytes into it.
		unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast(), slice.len()) }
	}

	fn payload_ptr(&self) -> *const u8 {
		// SAFETY: `CANARY_LEN <= self.buf.len()`.
		unsafe { self.buf.as_ptr().add(CANARY_LEN) }
	}

	fn payload_mut_ptr(&mut self) -> *mut u8 {
		// SAFETY: `CANARY_LEN <= self.buf.len()`.
		unsafe { self.buf.as_mut_ptr().add(CANARY_LEN) }
	}

	fn check_canaries(&self, label: &str) {
		assert!(
			self.buf[..CANARY_LEN].iter().all(|&b| b == CANARY_BYTE),
			"{label}: leading canary corrupted"
		);
		assert!(
			self.buf[CANARY_LEN + self.payload_len..].iter().all(|&b| b == CANARY_BYTE),
			"{label}: trailing canary corrupted"
		);
	}
}

const DTYPES: [DType; 4] = [DType::F32, DType::F64, DType::C32, DType::C64];

fn elem(dtype: DType) -> (usize, bool) {
	match dtype {
		DType::F32 => (4, false),
		DType::F64 => (8, false),
		DType::C32 => (8, true),
		DType::C64 => (16, true),
	}
}

fn instrs() -> Vec<InstrSet> {
	let mut v = Vec::new();
	if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
		v.push(InstrSet::Avx256);
	} else {
		println!("skip: no AVX2/FMA on this host");
	}
	if is_x86_feature_detected!("avx512f") {
		v.push(InstrSet::Avx512);
	} else {
		println!("skip: no AVX-512F on this host");
	}
	v
}

#[derive(Clone, Copy, Debug)]
struct Case {
	m: usize,
	n: usize,
	k: usize,
	dst_row_major: bool,
	lhs_row_major: bool,
	kind: DstKind,
	beta: Accum,
	conj_lhs: bool,
	conj_rhs: bool,
}

struct Buf {
	words: Vec<u64>,
}

impl Buf {
	fn new(dtype: DType, len: usize, seed: u64) -> Self {
		let (size, _) = elem(dtype);
		let n_words = (len * size).div_ceil(8).max(1);
		let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
		let mut next = || {
			x ^= x << 13;
			x ^= x >> 7;
			x ^= x << 17;
			(x >> 11) as f64 / (1u64 << 52) as f64 - 1.0
		};
		let words = (0..n_words)
			.map(|_| match dtype {
				DType::F64 | DType::C64 => next().to_bits(),
				DType::F32 | DType::C32 => (next() as f32).to_bits() as u64 | ((next() as f32).to_bits() as u64) << 32,
			})
			.collect();
		Self { words }
	}
	fn ptr(&self) -> *const () {
		self.words.as_ptr() as *const ()
	}
	fn ptr_mut(&mut self) -> *mut () {
		self.words.as_mut_ptr() as *mut ()
	}
}

struct Operands {
	dst: Buf,
	lhs: Buf,
	rhs: Buf,
	alpha: Buf,
}

impl Operands {
	fn new(dtype: DType, c: Case) -> Self {
		Self {
			dst: Buf::new(dtype, c.m * c.n, 3),
			lhs: Buf::new(dtype, c.m * c.k, 1),
			rhs: Buf::new(dtype, c.k * c.n, 2),
			alpha: Buf::new(dtype, 1, 4),
		}
	}
}

fn strides(c: Case) -> (isize, isize, isize, isize, isize, isize) {
	let (drs, dcs) = if c.dst_row_major { (c.n as isize, 1) } else { (1, c.m as isize) };
	let (lrs, lcs) = if c.lhs_row_major { (c.k as isize, 1) } else { (1, c.m as isize) };
	let (rrs, rcs) = (1isize, c.k as isize);
	(drs, dcs, lrs, lcs, rrs, rcs)
}

fn run_scratch(dtype: DType, instr: InstrSet, c: Case, fork: &dyn Fork) -> Vec<u64> {
	let mut ops = Operands::new(dtype, c);
	let (drs, dcs, lrs, lcs, rrs, rcs) = strides(c);
	let (_, cplx) = elem(dtype);
	let (cl, cr) = if cplx { (c.conj_lhs, c.conj_rhs) } else { (false, false) };
	let mut scratch_mem = vec![0u8; MilliScratch::required(c.m, c.n)];
	// SAFETY: `ops` buffers match `(c.m, c.n, c.k)` and strides; `fork` honours the `Fork` contract.
	unsafe {
		gemm_with_scratch(
			dtype,
			IType::U64,
			instr,
			c.m,
			c.n,
			c.k,
			ops.dst.ptr_mut(),
			drs,
			dcs,
			std::ptr::null(),
			std::ptr::null(),
			c.kind,
			c.beta,
			ops.lhs.ptr(),
			lrs,
			lcs,
			cl,
			std::ptr::null(),
			0,
			ops.rhs.ptr(),
			rrs,
			rcs,
			cr,
			ops.alpha.ptr(),
			fork,
			MilliScratch::new(&mut scratch_mem),
		);
	}
	ops.dst.words
}

fn run_packing(dtype: DType, instr: InstrSet, c: Case, fork: &dyn Fork, ranges: &[std::ops::Range<usize>]) -> Vec<u64> {
	let mut ops = Operands::new(dtype, c);
	let (drs, dcs, lrs, lcs, rrs, rcs) = strides(c);
	let (_, cplx) = elem(dtype);
	let (cl, cr) = if cplx { (c.conj_lhs, c.conj_rhs) } else { (false, false) };
	let slab_bytes = gemm_packing_bytes(dtype, instr, c.m, c.n, c.k);
	let scratch_bytes = MilliScratch::required_for_domains(c.m, c.n, ranges.len());

	let mut scratch_slab = GuardedSlab::new(scratch_bytes, 0xCC);
	let mut slabs: Vec<GuardedSlab> = ranges
		.iter()
		.enumerate()
		.map(|(i, _)| GuardedSlab::new(slab_bytes, 0xD0u8.wrapping_add(i as u8)))
		.collect();

	{
		let mut domains: Vec<PackDomain<'_>> = ranges
			.iter()
			.zip(slabs.iter_mut())
			.map(|(r, s)| PackDomain {
				participants: r.clone(),
				storage: s.payload_uninit_mut(),
			})
			.collect();
		// SAFETY: `ops` buffers match `(c.m, c.n, c.k)` and strides; `domains` partitions
		// `0..fork.width().max(1)` with `slab_bytes` bytes each.
		unsafe {
			gemm_with_packing(
				dtype,
				IType::U64,
				instr,
				c.m,
				c.n,
				c.k,
				ops.dst.ptr_mut(),
				drs,
				dcs,
				std::ptr::null(),
				std::ptr::null(),
				c.kind,
				c.beta,
				ops.lhs.ptr(),
				lrs,
				lcs,
				cl,
				std::ptr::null(),
				0,
				ops.rhs.ptr(),
				rrs,
				rcs,
				cr,
				ops.alpha.ptr(),
				fork,
				MilliScratch::from_uninit(scratch_slab.payload_uninit_mut()),
				&mut domains,
			);
		}
	}

	scratch_slab.check_canaries("MilliScratch");
	for (i, slab) in slabs.iter().enumerate() {
		slab.check_canaries(&format!("domain {i} slab"));
	}
	ops.dst.words
}

/// With one domain, `gemm_with_packing` matches `gemm_with_scratch` bit-for-bit across all 4 dtypes
/// and both instruction sets, including row/column major, wide, multi-k, triangular, and Add/Replace.
#[test]
fn single_domain_matches_gemm_with_scratch_bit_for_bit() {
	let fork = SeqFork(4);
	let shapes = [
		(1, 1, 1),
		(7, 5, 3),
		(37, 41, 29),
		(64, 64, 64),
		(200, 200, 600),
		(64, 301, 40),
		(301, 64, 40),
		(513, 129, 33),
	];
	for instr in instrs() {
		for dtype in DTYPES {
			for (m, n, k) in shapes {
				for (i, (dst_row_major, lhs_row_major)) in [(false, false), (true, false), (false, true)].into_iter().enumerate() {
					let c = Case {
						m,
						n,
						k,
						dst_row_major,
						lhs_row_major,
						kind: match i {
							1 if m == n => DstKind::Lower,
							2 if m == n => DstKind::Upper,
							_ => DstKind::Full,
						},
						beta: if i % 2 == 0 { Accum::Replace } else { Accum::Add },
						conj_lhs: i == 1,
						conj_rhs: i == 2,
					};
					let want = run_scratch(dtype, instr, c, &fork);
					let got = run_packing(dtype, instr, c, &fork, std::slice::from_ref(&(0..4)));
					assert!(got == want, "1-domain mismatch: {dtype:?} {instr:?} {c:?}");
				}
			}
		}
	}
}

/// Width 0 and width 1 run inline without calling `Fork::run`, and match serial `gemm`.
#[test]
fn width_zero_and_one_run_inline_and_match_serial() {
	struct PanicFork(usize);
	impl Fork for PanicFork {
		fn width(&self) -> usize {
			self.0
		}
		fn run(&self, _f: &(dyn Fn(usize) + Sync)) {
			panic!("Fork::run must not be called for width {}", self.0);
		}
	}

	let c = Case {
		m: 129,
		n: 97,
		k: 80,
		dst_row_major: false,
		lhs_row_major: true,
		kind: DstKind::Full,
		beta: Accum::Add,
		conj_lhs: false,
		conj_rhs: false,
	};
	for instr in instrs() {
		for dtype in DTYPES {
			let mut want = Operands::new(dtype, c);
			let (drs, dcs, lrs, lcs, rrs, rcs) = strides(c);
			// SAFETY: `want` buffers match `c`.
			unsafe {
				gemm(
					dtype,
					IType::U64,
					instr,
					c.m,
					c.n,
					c.k,
					want.dst.ptr_mut(),
					drs,
					dcs,
					std::ptr::null(),
					std::ptr::null(),
					c.kind,
					c.beta,
					want.lhs.ptr(),
					lrs,
					lcs,
					false,
					std::ptr::null(),
					0,
					want.rhs.ptr(),
					rrs,
					rcs,
					false,
					want.alpha.ptr(),
					1,
				);
			}
			for w in [0, 1] {
				let got = run_packing(dtype, instr, c, &PanicFork(w), std::slice::from_ref(&(0..1)));
				assert!(got == want.dst.words, "width {w} mismatch: {dtype:?} {instr:?}");
			}
		}
	}
}

/// Concurrent two- and three-domain runs match `gemm_with_scratch` bit-for-bit across all 4 dtypes
/// and both instruction sets.
#[test]
fn multi_domain_concurrent_matches_gemm_with_scratch_bit_for_bit() {
	let cases = [
		Case {
			m: 200,
			n: 200,
			k: 600,
			dst_row_major: false,
			lhs_row_major: false,
			kind: DstKind::Full,
			beta: Accum::Replace,
			conj_lhs: false,
			conj_rhs: true,
		},
		Case {
			m: 257,
			n: 193,
			k: 129,
			dst_row_major: true,
			lhs_row_major: true,
			kind: DstKind::Full,
			beta: Accum::Add,
			conj_lhs: true,
			conj_rhs: false,
		},
		Case {
			m: 64,
			n: 320,
			k: 96,
			dst_row_major: false,
			lhs_row_major: false,
			kind: DstKind::Full,
			beta: Accum::Replace,
			conj_lhs: false,
			conj_rhs: false,
		},
		Case {
			m: 192,
			n: 192,
			k: 70,
			dst_row_major: false,
			lhs_row_major: false,
			kind: DstKind::Lower,
			beta: Accum::Add,
			conj_lhs: false,
			conj_rhs: false,
		},
	];
	let fork4 = ScopeFork(4);
	let fork5 = ScopeFork(5);
	for instr in instrs() {
		for dtype in DTYPES {
			for c in cases {
				let want = run_scratch(dtype, instr, c, &fork4);
				let got2 = run_packing(dtype, instr, c, &fork4, &[0..2, 2..4]);
				assert!(got2 == want, "2-domain concurrent mismatch: {dtype:?} {instr:?} {c:?}");
				let got_asym = run_packing(dtype, instr, c, &fork4, &[0..1, 1..4]);
				assert!(got_asym == want, "asymmetric 2-domain mismatch: {dtype:?} {instr:?} {c:?}");
				let got3 = run_packing(dtype, instr, c, &fork5, &[0..2, 2..3, 3..5]);
				assert!(got3 == want, "3-domain concurrent mismatch: {dtype:?} {instr:?} {c:?}");
			}
		}
	}
}

/// Deterministic two-domain page-touch audit:
/// - records every 4096-byte page modified during each `f(j)` call and between `Fork::run` calls;
/// - asserts every write to domain `d`'s slab comes exclusively from a participant in domain `d`;
/// - asserts zero bytes of any domain slab are touched by the caller outside `f(j)`;
/// - poisons domain 0's slab with `0xFF` (NaN) right after domain 0 finishes, proving domain 1
///   never reads domain 0's slab either;
/// - checks both standard (Stage 2 LHS pack) and tall (Stage 1 RHS pre-pack + Stage 2 LHS pack)
///   products, and verifies bit-identical output against `gemm_with_scratch`.
#[test]
fn two_domains_page_touch_isolation_and_read_poison() {
	struct SlabView {
		ptr: *mut u8,
		len: usize,
	}

	struct RecordingFork {
		width: usize,
		domain_split: usize,
		slabs: [SlabView; 2],
		state: RefCell<RecordState>,
		poison_domain0_after_stage2: bool,
	}

	struct RecordState {
		snapshots: [Vec<u8>; 2],
		/// `(participant_or_none_for_caller, slab_idx, page_idx)`
		writes: Vec<(Option<usize>, usize, usize)>,
		run_count: usize,
	}

	impl RecordingFork {
		fn snapshot_all(&self) -> [Vec<u8>; 2] {
			std::array::from_fn(|s| {
				// SAFETY: `RecordingFork` runs strictly sequentially on the calling thread while
				// no participant is active, so reading the slab bytes for diffing is race-free.
				unsafe { std::slice::from_raw_parts(self.slabs[s].ptr, self.slabs[s].len).to_vec() }
			})
		}

		fn diff_and_update(&self, who: Option<usize>) {
			let now = self.snapshot_all();
			let mut st = self.state.borrow_mut();
			let RecordState { snapshots, writes, .. } = &mut *st;
			for s in 0..2 {
				let prev = &snapshots[s];
				let cur = &now[s];
				let n_pages = cur.len().div_ceil(PAGE_BYTES);
				for p in 0..n_pages {
					let lo = p * PAGE_BYTES;
					let hi = (lo + PAGE_BYTES).min(cur.len());
					if prev[lo..hi] != cur[lo..hi] {
						writes.push((who, s, p));
					}
				}
			}
			*snapshots = now;
		}
	}

	impl Fork for RecordingFork {
		fn width(&self) -> usize {
			self.width
		}
		fn run(&self, f: &(dyn Fn(usize) + Sync)) {
			// Check whether anything outside `f(j)` (e.g. caller thread) touched either slab.
			self.diff_and_update(None);
			let run_idx = {
				let mut st = self.state.borrow_mut();
				let idx = st.run_count;
				st.run_count += 1;
				idx
			};
			for j in 0..self.width {
				f(j);
				self.diff_and_update(Some(j));
				// After domain 0 finishes in a single-stage (non-tall) product, overwrite domain 0's
				// entire slab with 0xFF (NaN) before domain 1 starts, proving domain 1 never reads it.
				if self.poison_domain0_after_stage2 && j + 1 == self.domain_split {
					// SAFETY: Sequential fork; domain 0 has finished and domain 1 must not access slab 0.
					unsafe {
						std::ptr::write_bytes(self.slabs[0].ptr, 0xFF, self.slabs[0].len);
					}
					self.state.borrow_mut().snapshots[0].fill(0xFF);
				}
			}
			let _ = run_idx;
		}
	}

	let test_cases = [
		// (label, shape, poison_domain0_after_stage2, require_both_domains_write)
		// Standard square product (n > 3 * nr * width => LHS always packed in Stage 2; read-poison enabled)
		(
			"square-256x256x128",
			Case {
				m: 256,
				n: 256,
				k: 128,
				dst_row_major: false,
				lhs_row_major: false,
				kind: DstKind::Full,
				beta: Accum::Replace,
				conj_lhs: false,
				conj_rhs: false,
			},
			true,
			true,
		),
		// Wide product (Stage 1 skipped; lazy Stage 2 packing; read-poison enabled)
		(
			"wide-96x320x96",
			Case {
				m: 96,
				n: 320,
				k: 96,
				dst_row_major: false,
				lhs_row_major: true,
				kind: DstKind::Full,
				beta: Accum::Add,
				conj_lhs: false,
				conj_rhs: false,
			},
			true,
			true,
		),
		// Multi-k product (depth > DEPTH_BLOCK = 512; two k-blocks; read-poison enabled)
		(
			"multi-k-192x192x576",
			Case {
				m: 192,
				n: 192,
				k: 576,
				dst_row_major: false,
				lhs_row_major: false,
				kind: DstKind::Full,
				beta: Accum::Replace,
				conj_lhs: false,
				conj_rhs: false,
			},
			true,
			true,
		),
		// Tall product with unit-stride LHS: on hosts with L3 <= ~97.7 MiB, `m >= l3_r` triggers
		// `tall` so Stage 1 cooperative RHS pre-pack and Stage 2 LHS pack both run; on larger-L3
		// hosts (`m < l3_r`), `n = 32 <= 3 * nr * width` and unit-stride `lhs` legitimately skip
		// packing for both domains while still checking strict slab isolation.
		(
			"tall-200000x32x16",
			Case {
				m: 200_000,
				n: 32,
				k: 16,
				dst_row_major: false,
				lhs_row_major: false,
				kind: DstKind::Full,
				beta: Accum::Replace,
				conj_lhs: false,
				conj_rhs: false,
			},
			false,
			false,
		),
		// Tall product with non-unit LHS row stride: `lhs_rs != sizeof` forces LHS packing in both
		// domains on every host regardless of L3 size (plus Stage 1 RHS pre-pack when `m >= l3_r`).
		(
			"tall-strided-200000x32x16",
			Case {
				m: 200_000,
				n: 32,
				k: 16,
				dst_row_major: false,
				lhs_row_major: true,
				kind: DstKind::Full,
				beta: Accum::Replace,
				conj_lhs: false,
				conj_rhs: false,
			},
			false,
			true,
		),
	];

	for instr in instrs() {
		for (label, c, poison, require_both_write) in test_cases {
			let dtype = DType::F64;
			let slab_bytes = gemm_packing_bytes(dtype, instr, c.m, c.n, c.k);
			let scratch_bytes = MilliScratch::required_for_domains(c.m, c.n, 2);

			let mut slab0 = GuardedSlab::new(slab_bytes, 0xA5);
			let mut slab1 = GuardedSlab::new(slab_bytes, 0x5A);
			let mut scratch_slab = GuardedSlab::new(scratch_bytes, 0xCC);

			let fork = RecordingFork {
				width: 4,
				domain_split: 2,
				slabs: [
					SlabView {
						ptr: slab0.payload_mut_ptr(),
						len: slab_bytes,
					},
					SlabView {
						ptr: slab1.payload_mut_ptr(),
						len: slab_bytes,
					},
				],
				state: RefCell::new(RecordState {
					snapshots: [vec![0xA5; slab_bytes], vec![0x5A; slab_bytes]],
					writes: Vec::new(),
					run_count: 0,
				}),
				poison_domain0_after_stage2: poison,
			};

			let mut ops = Operands::new(dtype, c);
			let (drs, dcs, lrs, lcs, rrs, rcs) = strides(c);
			{
				let mut domains = [
					PackDomain {
						participants: 0..2,
						storage: slab0.payload_uninit_mut(),
					},
					PackDomain {
						participants: 2..4,
						storage: slab1.payload_uninit_mut(),
					},
				];
				// SAFETY: `ops` buffers match `c`; `domains` partitions `0..4` with disjoint slabs.
				unsafe {
					gemm_with_packing(
						dtype,
						IType::U64,
						instr,
						c.m,
						c.n,
						c.k,
						ops.dst.ptr_mut(),
						drs,
						dcs,
						std::ptr::null(),
						std::ptr::null(),
						c.kind,
						c.beta,
						ops.lhs.ptr(),
						lrs,
						lcs,
						false,
						std::ptr::null(),
						0,
						ops.rhs.ptr(),
						rrs,
						rcs,
						false,
						ops.alpha.ptr(),
						&fork,
						MilliScratch::from_uninit(scratch_slab.payload_uninit_mut()),
						&mut domains,
					);
				}
			}
			// Also verify nothing touched the slabs after the final `Fork::run` returned.
			fork.diff_and_update(None);

			let want = run_scratch(dtype, instr, c, &SeqFork(4));
			assert!(ops.dst.words == want, "{label} {instr:?}: 2-domain result differs from gemm_with_scratch");

			let st = fork.state.borrow();
			let mut dom0_pages = 0usize;
			let mut dom1_pages = 0usize;
			for &(who, slab_idx, page_idx) in &st.writes {
				match who {
					None => panic!("{label} {instr:?}: caller outside Fork::run wrote slab {slab_idx} page {page_idx}"),
					Some(j) => {
						let expected_slab = usize::from(j >= 2);
						assert_eq!(
							slab_idx, expected_slab,
							"{label} {instr:?}: participant {j} (domain {expected_slab}) wrote foreign slab {slab_idx} page {page_idx}"
						);
						if slab_idx == 0 {
							dom0_pages += 1;
						} else {
							dom1_pages += 1;
						}
					},
				}
			}
			if require_both_write {
				assert!(dom0_pages > 0, "{label} {instr:?}: domain 0 never wrote its own slab");
				assert!(dom1_pages > 0, "{label} {instr:?}: domain 1 never wrote its own slab");
			} else {
				// On hosts where this shape legitimately skips packing (e.g. `m < l3_r`,
				// `n <= 3 * nr * width`, unit-stride `lhs`), neither domain writes its slab;
				// whenever packing does run, both domains must participate.
				assert_eq!(
					dom0_pages > 0,
					dom1_pages > 0,
					"{label} {instr:?}: asymmetric domain slab writes (dom0={dom0_pages}, dom1={dom1_pages})"
				);
			}

			slab0.check_canaries(&format!("{label} slab0"));
			slab1.check_canaries(&format!("{label} slab1"));
			scratch_slab.check_canaries(&format!("{label} scratch"));
			// Keep pointer helper alive so clippy does not flag dead code.
			assert!(!slab0.payload_ptr().is_null());
		}
	}
}

/// One domain's packing slab is reused across products of that domain (no per-product
/// allocation or aliasing), and remains isolated from the other domain's slab.
#[test]
fn slabs_are_reused_across_products_and_not_aliased() {
	let shapes = [(128, 128, 64), (64, 160, 48), (96, 96, 96)];
	let fork = SeqFork(4);
	let ranges = [0..2, 2..4];
	for instr in instrs() {
		let dtype = DType::F64;
		let slab_bytes = shapes
			.iter()
			.map(|&(m, n, k)| gemm_packing_bytes(dtype, instr, m, n, k))
			.max()
			.unwrap();
		let scratch_bytes = shapes
			.iter()
			.map(|&(m, n, _k)| MilliScratch::required_for_domains(m, n, 2))
			.max()
			.unwrap();
		let mut slab0 = GuardedSlab::new(slab_bytes, 0xA5);
		let mut slab1 = GuardedSlab::new(slab_bytes, 0x5A);
		let mut scratch_slab = GuardedSlab::new(scratch_bytes, 0xCC);
		for (m, n, k) in shapes {
			let c = Case {
				m,
				n,
				k,
				dst_row_major: false,
				lhs_row_major: false,
				kind: DstKind::Full,
				beta: Accum::Replace,
				conj_lhs: false,
				conj_rhs: false,
			};
			let want = run_scratch(dtype, instr, c, &fork);
			let mut ops = Operands::new(dtype, c);
			let (drs, dcs, lrs, lcs, rrs, rcs) = strides(c);
			{
				let mut domains = [
					PackDomain {
						participants: ranges[0].clone(),
						storage: slab0.payload_uninit_mut(),
					},
					PackDomain {
						participants: ranges[1].clone(),
						storage: slab1.payload_uninit_mut(),
					},
				];
				// SAFETY: `ops` buffers match `c`; `domains` partitions `0..4` with disjoint,
				// sufficiently long slabs reused from the previous product.
				unsafe {
					gemm_with_packing(
						dtype,
						IType::U64,
						instr,
						m,
						n,
						k,
						ops.dst.ptr_mut(),
						drs,
						dcs,
						std::ptr::null(),
						std::ptr::null(),
						c.kind,
						c.beta,
						ops.lhs.ptr(),
						lrs,
						lcs,
						false,
						std::ptr::null(),
						0,
						ops.rhs.ptr(),
						rrs,
						rcs,
						false,
						ops.alpha.ptr(),
						&fork,
						MilliScratch::from_uninit(scratch_slab.payload_uninit_mut()),
						&mut domains,
					);
				}
			}
			assert!(ops.dst.words == want, "reused-slab mismatch: {instr:?} {m}x{n}x{k}");
			slab0.check_canaries("reused slab0");
			slab1.check_canaries("reused slab1");
			scratch_slab.check_canaries("reused scratch");
			// Dirty both slabs before the next product so stale bytes cannot mask a missing write.
			// SAFETY: The previous call finished; no participant is active.
			unsafe {
				std::ptr::write_bytes(slab0.payload_mut_ptr(), 0xFF, slab_bytes);
				std::ptr::write_bytes(slab1.payload_mut_ptr(), 0xFF, slab_bytes);
				std::ptr::write_bytes(scratch_slab.payload_mut_ptr(), 0xFF, scratch_bytes);
			}
		}
	}
}

/// Shape-dependent sizing: `64 x 64 x 64` is well under one L3 (in fact under 128 KiB),
/// empty shapes return `0`, and huge shapes stay bounded at L3 blocking rather than growing
/// proportionally to `m * k`.
#[test]
fn shape_dependent_stack_and_packing_bytes() {
	let one_mib = 1024 * 1024;
	for instr in [InstrSet::Avx256, InstrSet::Avx512] {
		for dtype in DTYPES {
			assert_eq!(gemm_stack_bytes(dtype, instr, 0, 64, 64), 0);
			assert_eq!(gemm_stack_bytes(dtype, instr, 64, 0, 64), 0);
			assert_eq!(gemm_stack_bytes(dtype, instr, 64, 64, 0), 0);
			assert_eq!(gemm_packing_bytes(dtype, instr, 0, 64, 64), 0);
			assert_eq!(gemm_packing_bytes(dtype, instr, 64, 0, 64), 0);
			assert_eq!(gemm_packing_bytes(dtype, instr, 64, 64, 0), 0);

			let small_stack = gemm_stack_bytes(dtype, instr, 64, 64, 64);
			let small_pack = gemm_packing_bytes(dtype, instr, 64, 64, 64);
			assert!(small_stack > 0, "{dtype:?} {instr:?}: small stack bytes must be positive");
			assert!(
				small_stack < 128 * 1024,
				"{dtype:?} {instr:?}: gemm_stack_bytes(64x64x64) = {small_stack} should be well under one L2/L3"
			);
			assert!(
				small_pack < 128 * 1024,
				"{dtype:?} {instr:?}: gemm_packing_bytes(64x64x64) = {small_pack} should be well under one L2/L3"
			);
			assert!(
				small_pack >= small_stack,
				"{dtype:?} {instr:?}: packing bytes ({small_pack}) must cover inline width-1 stack bytes ({small_stack})"
			);

			// Huge shape is capped at L3 blocking (does not grow linearly with 1_000_000 rows).
			let huge_stack = gemm_stack_bytes(dtype, instr, 1_000_000, 1_000_000, 4096);
			let huge_pack = gemm_packing_bytes(dtype, instr, 1_000_000, 1_000_000, 4096);
			assert!(huge_stack >= small_stack);
			assert!(huge_pack >= small_pack);
			// Even on a multi-hundred-MiB L3 host, 1_000_000 * 512 * sizeof would be >= 2 GiB;
			// L3-bounded blocking keeps both well below 1 GiB.
			assert!(
				huge_pack < 1024 * one_mib,
				"{dtype:?} {instr:?}: huge shape packing bytes ({huge_pack}) must stay L3-bounded"
			);
		}
	}
}

#[test]
#[should_panic(expected = "domain storage is shorter than gemm_packing_bytes")]
fn short_domain_storage_panics_before_writing_dst() {
	let fork = SeqFork(2);
	let mut dst = [42.0f64; 64 * 64];
	let lhs = [1.0f64; 64 * 64];
	let rhs = [1.0f64; 64 * 64];
	let alpha = [1.0f64];
	let mut scratch = vec![0u8; MilliScratch::required(64, 64)];
	let mut short = vec![MaybeUninit::<u8>::uninit(); 64];
	let mut domains = [PackDomain {
		participants: 0..2,
		storage: &mut short,
	}];
	// SAFETY: buffers match 64x64x64; panic must fire before any write.
	unsafe {
		gemm_with_packing(
			DType::F64,
			IType::U64,
			InstrSet::Avx256,
			64,
			64,
			64,
			dst.as_mut_ptr().cast(),
			1,
			64,
			std::ptr::null(),
			std::ptr::null(),
			DstKind::Full,
			Accum::Replace,
			lhs.as_ptr().cast(),
			1,
			64,
			false,
			std::ptr::null(),
			0,
			rhs.as_ptr().cast(),
			1,
			64,
			false,
			alpha.as_ptr().cast(),
			&fork,
			MilliScratch::new(&mut scratch),
			&mut domains,
		);
	}
}

#[test]
#[should_panic(expected = "contiguously partition")]
fn non_contiguous_domains_panic() {
	let fork = SeqFork(4);
	let mut dst = [0.0f64; 16];
	let lhs = [1.0f64; 16];
	let rhs = [1.0f64; 16];
	let alpha = [1.0f64];
	let need = gemm_packing_bytes(DType::F64, InstrSet::Avx256, 4, 4, 4);
	let mut scratch = vec![0u8; MilliScratch::required_for_domains(4, 4, 2)];
	let mut s0 = vec![MaybeUninit::<u8>::uninit(); need];
	let mut s1 = vec![MaybeUninit::<u8>::uninit(); need];
	let mut domains = [
		PackDomain {
			participants: 0..1,
			storage: &mut s0,
		},
		PackDomain {
			participants: 2..4,
			storage: &mut s1,
		},
	];
	// SAFETY: buffers match 4x4x4; panic fires during validation.
	unsafe {
		gemm_with_packing(
			DType::F64,
			IType::U64,
			InstrSet::Avx256,
			4,
			4,
			4,
			dst.as_mut_ptr().cast(),
			1,
			4,
			std::ptr::null(),
			std::ptr::null(),
			DstKind::Full,
			Accum::Replace,
			lhs.as_ptr().cast(),
			1,
			4,
			false,
			std::ptr::null(),
			0,
			rhs.as_ptr().cast(),
			1,
			4,
			false,
			alpha.as_ptr().cast(),
			&fork,
			MilliScratch::new(&mut scratch),
			&mut domains,
		);
	}
}

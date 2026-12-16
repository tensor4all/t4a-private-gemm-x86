//! `gemm_with_packing` allocates nothing and touches no thread-local packing memory on ANY call,
//! including the very first call on a fresh thread (for both single-domain and multi-domain runs).
//!
//! Run on its own so no sibling test allocates while the global counter is armed:
//! `cargo test --profile ci --test packing_alloc -- --nocapture --test-threads=1`

#![cfg(all(target_arch = "x86_64", feature = "rayon"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use private_gemm_x86::{Accum, DType, DstKind, Fork, IType, InstrSet, MilliScratch, PackDomain, gemm_packing_bytes, gemm_with_packing, init};

struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static COUNT_ALL: AtomicBool = AtomicBool::new(false);

thread_local! {
	static COUNTED: Cell<bool> = const { Cell::new(false) };
}

fn should_count() -> bool {
	COUNT_ALL.load(Ordering::Relaxed) || COUNTED.try_with(|c| c.get()).unwrap_or(false)
}

// SAFETY: Delegates directly to `System` after updating the atomic counter.
unsafe impl GlobalAlloc for Counting {
	unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
		if should_count() {
			ALLOCS.fetch_add(1, Ordering::Relaxed);
		}
		// SAFETY: Upheld by `GlobalAlloc` contract.
		unsafe { System.alloc(layout) }
	}
	unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
		if should_count() {
			ALLOCS.fetch_add(1, Ordering::Relaxed);
		}
		// SAFETY: Upheld by `GlobalAlloc` contract.
		unsafe { System.alloc_zeroed(layout) }
	}
	unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
		if should_count() {
			ALLOCS.fetch_add(1, Ordering::Relaxed);
		}
		// SAFETY: Upheld by `GlobalAlloc` contract.
		unsafe { System.realloc(ptr, layout, new_size) }
	}
	unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
		// SAFETY: Upheld by `GlobalAlloc` contract.
		unsafe { System.dealloc(ptr, layout) }
	}
}

#[global_allocator]
static ALLOC: Counting = Counting;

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

fn instrs() -> Vec<InstrSet> {
	let mut v = Vec::new();
	if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
		v.push(InstrSet::Avx256);
	}
	if is_x86_feature_detected!("avx512f") {
		v.push(InstrSet::Avx512);
	}
	v
}

const DTYPES: [(DType, usize); 4] = [(DType::F32, 4), (DType::F64, 8), (DType::C32, 8), (DType::C64, 16)];
const CANARY_LEN: usize = 4096;
const CANARY_BYTE: u8 = 0x5C;

#[test]
fn first_call_on_fresh_thread_allocates_nothing_single_and_multi_domain() {
	// Warm only the process-wide cache probe (`OnceLock`), never running any `gemm*` call here.
	init();

	type AllocCase<'a> = (usize, usize, usize, usize, &'a [std::ops::Range<usize>]);
	let single1 = 0..1;
	let single4 = 0..4;
	let cases: &[AllocCase<'_>] = &[
		(64, 64, 64, 1, std::slice::from_ref(&single1)),
		(64, 64, 64, 4, std::slice::from_ref(&single4)),
		(200, 200, 64, 4, &[0..2, 2..4]),
		(192, 192, 576, 4, &[0..2, 2..4]),
		(64, 300, 48, 4, &[0..1, 1..4]),
		(300, 64, 48, 6, &[0..2, 2..4, 4..6]),
	];

	for instr in instrs() {
		for &(dtype, sizeof) in &DTYPES {
			for &(m, n, k, width, ranges) in cases {
				let mut dst = vec![0u8; m * n * sizeof];
				let lhs = vec![0x3Fu8; m * k * sizeof];
				let rhs = vec![0x3Fu8; k * n * sizeof];
				let mut alpha = [0u8; 16];
				match dtype {
					DType::F32 | DType::C32 => alpha[..4].copy_from_slice(&1.0f32.to_ne_bytes()),
					DType::F64 | DType::C64 => alpha[..8].copy_from_slice(&1.0f64.to_ne_bytes()),
				}

				let slab_bytes = gemm_packing_bytes(dtype, instr, m, n, k);
				let scratch_bytes = MilliScratch::required_for_domains(m, n, ranges.len());

				let mut scratch_buf = vec![0xEEu8; scratch_bytes + 2 * CANARY_LEN];
				scratch_buf[..CANARY_LEN].fill(CANARY_BYTE);
				scratch_buf[CANARY_LEN + scratch_bytes..].fill(CANARY_BYTE);

				let mut slab_bufs: Vec<Vec<u8>> = (0..ranges.len())
					.map(|_| {
						let mut b = vec![0xDDu8; slab_bytes + 2 * CANARY_LEN];
						b[..CANARY_LEN].fill(CANARY_BYTE);
						b[CANARY_LEN + slab_bytes..].fill(CANARY_BYTE);
						b
					})
					.collect();

				let fork = SeqFork(width);

				// Run the very first call on a brand-new thread with the allocator counter armed.
				let (n_alloc, total) = std::thread::scope(|s| {
					s.spawn(|| {
						let scratch_payload = &mut scratch_buf[CANARY_LEN..CANARY_LEN + scratch_bytes];
						// SAFETY: `MaybeUninit<u8>` has identical layout to `u8`; kernel writes only
						// initialised bytes into the borrowed slice.
						let scratch_uninit =
							unsafe { std::slice::from_raw_parts_mut(scratch_payload.as_mut_ptr().cast::<MaybeUninit<u8>>(), scratch_payload.len()) };
						let mut domains: Vec<PackDomain<'_>> = ranges
							.iter()
							.zip(slab_bufs.iter_mut())
							.map(|(r, buf)| {
								let payload = &mut buf[CANARY_LEN..CANARY_LEN + slab_bytes];
								// SAFETY: `MaybeUninit<u8>` has identical layout to `u8`.
								let storage =
									unsafe { std::slice::from_raw_parts_mut(payload.as_mut_ptr().cast::<MaybeUninit<u8>>(), payload.len()) };
								PackDomain {
									participants: r.clone(),
									storage,
								}
							})
							.collect();

						let before = ALLOCS.load(Ordering::Relaxed);
						COUNTED.with(|f| f.set(true));
						COUNT_ALL.store(true, Ordering::Relaxed);

						// SAFETY: All operand pointers and strides match `(m, n, k)` and `dtype`.
						unsafe {
							gemm_with_packing(
								dtype,
								IType::U64,
								instr,
								m,
								n,
								k,
								dst.as_mut_ptr().cast(),
								1,
								m as isize,
								std::ptr::null(),
								std::ptr::null(),
								DstKind::Full,
								Accum::Replace,
								lhs.as_ptr().cast(),
								1,
								m as isize,
								false,
								std::ptr::null(),
								0,
								rhs.as_ptr().cast(),
								1,
								k as isize,
								false,
								alpha.as_ptr().cast(),
								&fork,
								MilliScratch::from_uninit(scratch_uninit),
								&mut domains,
							);
						}

						let n_alloc = ALLOCS.load(Ordering::Relaxed) - before;
						// Positive control: prove the counter is armed.
						std::hint::black_box(Box::new(0u64));
						COUNT_ALL.store(false, Ordering::Relaxed);
						COUNTED.with(|f| f.set(false));
						(n_alloc, ALLOCS.load(Ordering::Relaxed) - before)
					})
					.join()
					.unwrap()
				});

				assert_eq!(
					n_alloc, 0,
					"{dtype:?} {instr:?} ({m}x{n}x{k}) width={width} domains={ranges:?}: unexpected heap allocation"
				);
				assert_eq!(total, 1, "positive control failed: allocation counter not armed");

				assert!(
					scratch_buf[..CANARY_LEN].iter().all(|&b| b == CANARY_BYTE),
					"scratch leading canary corrupted"
				);
				assert!(
					scratch_buf[CANARY_LEN + scratch_bytes..].iter().all(|&b| b == CANARY_BYTE),
					"scratch trailing canary corrupted"
				);
				for (i, buf) in slab_bufs.iter().enumerate() {
					assert!(buf[..CANARY_LEN].iter().all(|&b| b == CANARY_BYTE), "slab {i} leading canary corrupted");
					assert!(
						buf[CANARY_LEN + slab_bytes..].iter().all(|&b| b == CANARY_BYTE),
						"slab {i} trailing canary corrupted"
					);
				}
			}
		}
	}
}

/// `gemm_team` (#37) on a fresh thread allocates nothing on its first call, for one domain, for
/// a spread map (members of a domain not adjacent) and for an inline width-1 fork.
#[test]
fn gemm_team_first_call_on_fresh_thread_allocates_nothing() {
	use private_gemm_x86::{DomainSlot, gemm_team, gemm_team_scratch};

	init();
	let slot = |domain, rank, width| DomainSlot { domain, rank, width };
	type TeamCase = (usize, usize, usize, usize, Vec<DomainSlot>);
	let cases: Vec<TeamCase> = vec![
		(64, 64, 64, 1, vec![slot(0, 0, 1)]),
		(64, 64, 64, 1, vec![slot(0, 0, 4), slot(0, 1, 4), slot(0, 2, 4), slot(0, 3, 4)]),
		(200, 200, 64, 2, vec![slot(0, 0, 2), slot(1, 0, 2), slot(0, 1, 2), slot(1, 1, 2)]),
		(192, 192, 576, 2, vec![slot(1, 0, 2), slot(0, 0, 2), slot(1, 1, 2), slot(0, 1, 2)]),
		(512, 1024, 16, 2, vec![slot(0, 0, 3), slot(1, 0, 1), slot(0, 1, 3), slot(0, 2, 3)]),
	];

	for instr in instrs() {
		for &(dtype, sizeof) in &DTYPES {
			for (m, n, k, n_domains, slots) in &cases {
				let (m, n, k, n_domains) = (*m, *n, *k, *n_domains);
				let mut dst = vec![0u8; m * n * sizeof];
				let lhs = vec![0x3Fu8; m * k * sizeof];
				let rhs = vec![0x3Fu8; k * n * sizeof];
				let mut alpha = [0u8; 16];
				match dtype {
					DType::F32 | DType::C32 => alpha[..4].copy_from_slice(&1.0f32.to_ne_bytes()),
					DType::F64 | DType::C64 => alpha[..8].copy_from_slice(&1.0f64.to_ne_bytes()),
				}
				let bytes = gemm_team_scratch(dtype, instr, m, n, k, 4).per_domain;
				let mut bufs: Vec<Vec<u8>> = (0..n_domains)
					.map(|_| {
						let mut b = vec![0xDDu8; bytes + 2 * CANARY_LEN];
						b[..CANARY_LEN].fill(CANARY_BYTE);
						b[CANARY_LEN + bytes..].fill(CANARY_BYTE);
						b
					})
					.collect();
				let fork = SeqFork(slots.len());

				let (n_alloc, total) = std::thread::scope(|s| {
					s.spawn(|| {
						let mut per_domain: Vec<&mut [MaybeUninit<u8>]> = bufs
							.iter_mut()
							.map(|b| {
								let payload = &mut b[CANARY_LEN..CANARY_LEN + bytes];
								// SAFETY: `MaybeUninit<u8>` has the layout of `u8`.
								unsafe { std::slice::from_raw_parts_mut(payload.as_mut_ptr().cast::<MaybeUninit<u8>>(), payload.len()) }
							})
							.collect();

						let before = ALLOCS.load(Ordering::Relaxed);
						COUNTED.with(|f| f.set(true));
						COUNT_ALL.store(true, Ordering::Relaxed);
						// SAFETY: All operand pointers and strides match `(m, n, k)` and `dtype`;
						// `slots` is a valid map with distinct ranks per domain.
						unsafe {
							gemm_team(
								dtype,
								IType::U64,
								instr,
								m,
								n,
								k,
								dst.as_mut_ptr().cast(),
								1,
								m as isize,
								std::ptr::null(),
								std::ptr::null(),
								DstKind::Full,
								Accum::Replace,
								lhs.as_ptr().cast(),
								1,
								m as isize,
								false,
								std::ptr::null(),
								0,
								rhs.as_ptr().cast(),
								1,
								k as isize,
								false,
								alpha.as_ptr().cast(),
								&fork,
								slots,
								&mut per_domain,
							);
						}
						let n_alloc = ALLOCS.load(Ordering::Relaxed) - before;
						// Positive control: prove the counter is armed.
						std::hint::black_box(Box::new(0u64));
						COUNT_ALL.store(false, Ordering::Relaxed);
						COUNTED.with(|f| f.set(false));
						(n_alloc, ALLOCS.load(Ordering::Relaxed) - before)
					})
					.join()
					.unwrap()
				});
				assert_eq!(n_alloc, 0, "{dtype:?} {instr:?} ({m}x{n}x{k}) {slots:?}: unexpected heap allocation");
				assert_eq!(total, 1, "positive control failed: allocation counter not armed");
				for (i, b) in bufs.iter().enumerate() {
					assert!(b[..CANARY_LEN].iter().all(|&x| x == CANARY_BYTE), "domain {i} leading canary corrupted");
					assert!(b[CANARY_LEN + bytes..].iter().all(|&x| x == CANARY_BYTE), "domain {i} trailing canary corrupted");
				}
			}
		}
	}
}

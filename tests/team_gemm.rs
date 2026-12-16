//! `gemm_team` and `gemm_team_scratch` (#37, #12, #13):
//! - the domain structure reaches the kernel as a per-participant `DomainSlot` map (members of one
//!   domain need not be adjacent), and every per-domain byte (slabs, job counter, pack flags) is in
//!   that domain's own storage;
//! - results are bit-for-bit those of `gemm_with_scratch`, for one domain and for spread maps, all
//!   4 dtypes and every instruction set the host has;
//! - with a spread map on a recording `Fork`, each domain's storage is written only by its own
//!   members, never by the calling thread (first touch stays inside the domain, #12);
//! - at small depth, the strip claim (#13) covers every output tile exactly once: a parallel
//!   product with `Accum::Add` equals the inline one bit for bit;
//! - shape-dependent sizing, and panics on malformed maps and short storage before `dst` is
//!   written.

#![cfg(all(target_arch = "x86_64", feature = "rayon"))]

use std::cell::RefCell;
use std::mem::MaybeUninit;

use private_gemm_x86::{
	Accum, DType, DomainSlot, DstKind, Fork, IType, InstrSet, MilliScratch, TeamScratch, gemm_packing_bytes, gemm_team, gemm_team_scratch,
	gemm_team_scratch_bound,
	gemm_with_scratch,
};

const PAGE_BYTES: usize = 4096;
const CANARY_LEN: usize = 4096;
const CANARY_BYTE: u8 = 0xA7;
const DTYPES: [DType; 4] = [DType::F32, DType::F64, DType::C32, DType::C64];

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

/// Runs the participants in reverse order on the calling thread: a domain's first arriving member
/// is then its highest index, not rank 0.
struct RevFork(usize);

impl Fork for RevFork {
	fn width(&self) -> usize {
		self.0
	}
	fn run(&self, f: &(dyn Fn(usize) + Sync)) {
		(0..self.0).rev().for_each(f);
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

fn sizeof(dtype: DType) -> usize {
	match dtype {
		DType::F32 => 4,
		DType::F64 | DType::C32 => 8,
		DType::C64 => 16,
	}
}

/// `map[p]` is participant `p`'s domain; ranks are given in increasing participant order.
fn slots(map: &[usize]) -> Vec<DomainSlot> {
	map.iter()
		.enumerate()
		.map(|(p, &d)| DomainSlot {
			domain: d,
			rank: map[..p].iter().filter(|&&e| e == d).count(),
			width: map.iter().filter(|&&e| e == d).count(),
		})
		.collect()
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
}

const fn case(m: usize, n: usize, k: usize) -> Case {
	Case {
		m,
		n,
		k,
		dst_row_major: false,
		lhs_row_major: false,
		kind: DstKind::Full,
		beta: Accum::Replace,
	}
}

/// Deterministic operands: small integers, so every product is exact in every dtype.
struct Operands {
	dst: Vec<u64>,
	lhs: Vec<u64>,
	rhs: Vec<u64>,
	alpha: [u64; 2],
}

fn fill(dtype: DType, len: usize, seed: u64) -> Vec<u64> {
	let bytes = len * sizeof(dtype);
	let mut words = vec![0u64; bytes.div_ceil(8).max(1)];
	let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
	let mut next = || {
		x ^= x << 13;
		x ^= x >> 7;
		x ^= x << 17;
		((x >> 40) % 7) as f64 - 3.0
	};
	match dtype {
		DType::F32 | DType::C32 => {
			let n = bytes / 4;
			for i in 0..n {
				let v = (next() as f32).to_bits() as u64;
				words[i / 2] |= v << (32 * (i % 2));
			}
		},
		DType::F64 | DType::C64 => {
			for w in words.iter_mut().take(bytes / 8) {
				*w = next().to_bits();
			}
		},
	}
	words
}

impl Operands {
	fn new(dtype: DType, c: Case) -> Self {
		let mut alpha = [0u64; 2];
		match dtype {
			DType::F32 | DType::C32 => alpha[0] = 2.0f32.to_bits() as u64,
			DType::F64 | DType::C64 => alpha[0] = 2.0f64.to_bits(),
		}
		Self {
			dst: fill(dtype, c.m * c.n, 3),
			lhs: fill(dtype, c.m * c.k, 1),
			rhs: fill(dtype, c.k * c.n, 2),
			alpha,
		}
	}
}

fn strides(c: Case) -> (isize, isize, isize, isize, isize, isize) {
	let (drs, dcs) = if c.dst_row_major { (c.n as isize, 1) } else { (1, c.m as isize) };
	let (lrs, lcs) = if c.lhs_row_major { (c.k as isize, 1) } else { (1, c.m as isize) };
	(drs, dcs, lrs, lcs, 1, c.k as isize)
}

fn run_scratch(dtype: DType, instr: InstrSet, c: Case, fork: &dyn Fork) -> Vec<u64> {
	let mut ops = Operands::new(dtype, c);
	let (drs, dcs, lrs, lcs, rrs, rcs) = strides(c);
	let mut scratch = vec![0u8; MilliScratch::required(c.m, c.n)];
	// SAFETY: the operand buffers match `c` and its strides; `fork` honours the `Fork` contract.
	unsafe {
		gemm_with_scratch(
			dtype,
			IType::U64,
			instr,
			c.m,
			c.n,
			c.k,
			ops.dst.as_mut_ptr().cast(),
			drs,
			dcs,
			std::ptr::null(),
			std::ptr::null(),
			c.kind,
			c.beta,
			ops.lhs.as_ptr().cast(),
			lrs,
			lcs,
			false,
			std::ptr::null(),
			0,
			ops.rhs.as_ptr().cast(),
			rrs,
			rcs,
			false,
			ops.alpha.as_ptr().cast(),
			fork,
			MilliScratch::new(&mut scratch),
		);
	}
	ops.dst
}

/// A buffer with canaries on both sides, filled with a poison byte.
struct Guarded {
	buf: Vec<u8>,
	len: usize,
}

impl Guarded {
	fn new(len: usize, poison: u8) -> Self {
		let mut buf = vec![poison; len + 2 * CANARY_LEN];
		buf[..CANARY_LEN].fill(CANARY_BYTE);
		buf[CANARY_LEN + len..].fill(CANARY_BYTE);
		Self { buf, len }
	}
	fn payload(&mut self) -> &mut [MaybeUninit<u8>] {
		let s = &mut self.buf[CANARY_LEN..CANARY_LEN + self.len];
		// SAFETY: `MaybeUninit<u8>` has the layout of `u8`, and the kernel writes only initialised bytes.
		unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), s.len()) }
	}
	fn check(&self, what: &str) {
		assert!(self.buf[..CANARY_LEN].iter().all(|&b| b == CANARY_BYTE), "{what}: leading canary");
		assert!(self.buf[CANARY_LEN + self.len..].iter().all(|&b| b == CANARY_BYTE), "{what}: trailing canary");
	}
}

fn run_team(dtype: DType, instr: InstrSet, c: Case, fork: &dyn Fork, map: &[usize]) -> Vec<u64> {
	let req = gemm_team_scratch(dtype, instr, c.m, c.n, c.k, 0);
	assert_eq!(req.per_member, 0);
	run_team_sized(dtype, instr, c, fork, map, req.per_domain)
}

/// `run_team` with `per_domain_len` bytes of storage per domain.
fn run_team_sized(dtype: DType, instr: InstrSet, c: Case, fork: &dyn Fork, map: &[usize], per_domain_len: usize) -> Vec<u64> {
	let mut ops = Operands::new(dtype, c);
	let (drs, dcs, lrs, lcs, rrs, rcs) = strides(c);
	let n_domains = map.iter().max().unwrap() + 1;
	let mut store: Vec<Guarded> = (0..n_domains).map(|d| Guarded::new(per_domain_len, 0xD0 + d as u8)).collect();
	let slots = slots(map);
	{
		let mut per_domain: Vec<&mut [MaybeUninit<u8>]> = store.iter_mut().map(|g| g.payload()).collect();
		// SAFETY: the operand buffers match `c` and its strides; `slots` is a valid map with
		// distinct ranks per domain.
		unsafe {
			gemm_team(
				dtype,
				IType::U64,
				instr,
				c.m,
				c.n,
				c.k,
				ops.dst.as_mut_ptr().cast(),
				drs,
				dcs,
				std::ptr::null(),
				std::ptr::null(),
				c.kind,
				c.beta,
				ops.lhs.as_ptr().cast(),
				lrs,
				lcs,
				false,
				std::ptr::null(),
				0,
				ops.rhs.as_ptr().cast(),
				rrs,
				rcs,
				false,
				ops.alpha.as_ptr().cast(),
				fork,
				&slots,
				&mut per_domain,
			);
		}
	}
	for (d, g) in store.iter().enumerate() {
		g.check(&format!("domain {d}"));
	}
	ops.dst
}

const CASES: [Case; 6] = [
	case(256, 256, 128),
	Case {
		lhs_row_major: true,
		beta: Accum::Add,
		..case(96, 320, 96)
	},
	case(192, 192, 576),
	Case {
		dst_row_major: true,
		..case(160, 72, 40)
	},
	Case {
		kind: DstKind::Lower,
		beta: Accum::Add,
		..case(130, 130, 70)
	},
	case(512, 1024, 16),
];

/// One domain covering the whole fork gives `gemm_with_scratch`'s output bit for bit.
#[test]
fn single_domain_matches_gemm_with_scratch_bit_for_bit() {
	for instr in instrs() {
		for dtype in DTYPES {
			for c in CASES {
				let want = run_scratch(dtype, instr, c, &SeqFork(4));
				assert!(
					run_team(dtype, instr, c, &SeqFork(4), &[0, 0, 0, 0]) == want,
					"{dtype:?} {instr:?} {c:?}: seq"
				);
				assert!(
					run_team(dtype, instr, c, &ScopeFork(4), &[0, 0, 0, 0]) == want,
					"{dtype:?} {instr:?} {c:?}: threads"
				);
			}
		}
	}
}

/// Spread maps (members of a domain not adjacent), uneven widths, an unused domain index and the
/// inline width-1 path all give `gemm_with_scratch`'s output bit for bit, on sequential, reversed
/// and threaded forks.
#[test]
fn spread_maps_match_gemm_with_scratch_bit_for_bit() {
	let maps: [&[usize]; 5] = [&[0, 1, 0, 1], &[1, 0, 1, 0], &[0, 1, 2, 0, 1, 2], &[2, 0, 0, 0, 2], &[0]];
	for instr in instrs() {
		for dtype in DTYPES {
			for c in CASES {
				for map in maps {
					let w = map.len();
					let want = run_scratch(dtype, instr, c, &SeqFork(w));
					assert!(run_team(dtype, instr, c, &SeqFork(w), map) == want, "{dtype:?} {instr:?} {c:?} {map:?}: seq");
					assert!(run_team(dtype, instr, c, &RevFork(w), map) == want, "{dtype:?} {instr:?} {c:?} {map:?}: rev");
					assert!(
						run_team(dtype, instr, c, &ScopeFork(w), map) == want,
						"{dtype:?} {instr:?} {c:?} {map:?}: threads"
					);
				}
			}
		}
	}
}

/// With the spread map `[0, 1, 0, 1]` on a recording sequential `Fork`, every page of domain
/// `d`'s storage that changes is changed by a member of domain `d`: never by the other domain and
/// never by the calling thread between or after the `Fork::run` sections. This covers the slabs
/// and the per-domain job counter and pack flags, so all of a domain's memory is first-touched by
/// its own members (#12). Both domains write their storage.
#[test]
fn spread_map_storage_is_written_only_by_its_domain() {
	struct View {
		ptr: *mut u8,
		len: usize,
	}
	struct Recording {
		map: Vec<usize>,
		views: Vec<View>,
		snaps: RefCell<Vec<Vec<u8>>>,
		/// `(participant, or None for the caller; domain; page)`
		writes: RefCell<Vec<(Option<usize>, usize, usize)>>,
	}
	impl Recording {
		fn diff(&self, who: Option<usize>) {
			let mut snaps = self.snaps.borrow_mut();
			for (d, v) in self.views.iter().enumerate() {
				// SAFETY: the fork is sequential and no participant runs during the diff.
				let now = unsafe { std::slice::from_raw_parts(v.ptr, v.len) };
				for p in 0..v.len.div_ceil(PAGE_BYTES) {
					let r = p * PAGE_BYTES..((p + 1) * PAGE_BYTES).min(v.len);
					if snaps[d][r.clone()] != now[r.clone()] {
						self.writes.borrow_mut().push((who, d, p));
					}
				}
				snaps[d].copy_from_slice(now);
			}
		}
	}
	impl Fork for Recording {
		fn width(&self) -> usize {
			self.map.len()
		}
		fn run(&self, f: &(dyn Fn(usize) + Sync)) {
			self.diff(None);
			for j in 0..self.map.len() {
				f(j);
				self.diff(Some(j));
			}
		}
	}

	let map = [0usize, 1, 0, 1];
	let slots = slots(&map);
	let cases = [
		case(256, 256, 128),
		Case {
			lhs_row_major: true,
			..case(96, 320, 96)
		},
		case(192, 192, 576),
		case(512, 1024, 16),
	];
	for instr in instrs() {
		for c in cases {
			let dtype = DType::F64;
			let req = gemm_team_scratch(dtype, instr, c.m, c.n, c.k, 2);
			let mut store = [Guarded::new(req.per_domain, 0xA5), Guarded::new(req.per_domain, 0x5A)];
			let views: Vec<View> = store
				.iter_mut()
				.map(|g| View {
					ptr: g.payload().as_mut_ptr().cast(),
					len: req.per_domain,
				})
				.collect();
			let fork = Recording {
				map: map.to_vec(),
				snaps: RefCell::new(vec![vec![0xA5; req.per_domain], vec![0x5A; req.per_domain]]),
				views,
				writes: RefCell::new(Vec::new()),
			};
			let mut ops = Operands::new(dtype, c);
			let (drs, dcs, lrs, lcs, rrs, rcs) = strides(c);
			{
				let [s0, s1] = &mut store;
				let mut per_domain = [s0.payload(), s1.payload()];
				// SAFETY: the operand buffers match `c`; `slots` is a valid map.
				unsafe {
					gemm_team(
						dtype,
						IType::U64,
						instr,
						c.m,
						c.n,
						c.k,
						ops.dst.as_mut_ptr().cast(),
						drs,
						dcs,
						std::ptr::null(),
						std::ptr::null(),
						c.kind,
						c.beta,
						ops.lhs.as_ptr().cast(),
						lrs,
						lcs,
						false,
						std::ptr::null(),
						0,
						ops.rhs.as_ptr().cast(),
						rrs,
						rcs,
						false,
						ops.alpha.as_ptr().cast(),
						&fork,
						&slots,
						&mut per_domain,
					);
				}
			}
			fork.diff(None);
			assert!(ops.dst == run_scratch(dtype, instr, c, &SeqFork(4)), "{instr:?} {c:?}: result");

			let mut pages = [0usize; 2];
			for &(who, d, p) in fork.writes.borrow().iter() {
				match who {
					None => panic!("{instr:?} {c:?}: the caller wrote domain {d} page {p}"),
					Some(j) => {
						assert_eq!(map[j], d, "{instr:?} {c:?}: participant {j} (domain {}) wrote domain {d} page {p}", map[j]);
						pages[d] += 1;
					},
				}
			}
			assert!(pages[0] > 0 && pages[1] > 0, "{instr:?} {c:?}: a domain never wrote its storage: {pages:?}");
			store[0].check("domain 0");
			store[1].check("domain 1");
		}
	}
}

/// Small-depth products whose job range spans at least two column strips per member take the
/// strip claim (#13). With `Accum::Add` into a non-zero `dst`, a tile skipped or computed twice
/// would change the output, so equality with the inline (width 1) product, bit for bit, checks
/// that every tile is computed exactly once. Widths 2, 3, 4 and a two-domain spread map.
#[test]
fn small_depth_strip_claim_covers_every_tile_once() {
	let cases = [
		Case {
			beta: Accum::Add,
			..case(512, 1024, 16)
		},
		Case {
			beta: Accum::Add,
			..case(300, 2000, 64)
		},
		Case {
			beta: Accum::Add,
			lhs_row_major: true,
			..case(97, 1500, 8)
		},
	];
	let maps: [&[usize]; 4] = [&[0, 0], &[0, 0, 0], &[0, 0, 0, 0], &[0, 1, 0, 1]];
	for instr in instrs() {
		for dtype in DTYPES {
			for c in cases {
				let want = run_team(dtype, instr, c, &SeqFork(1), &[0]);
				for map in maps {
					let w = map.len();
					assert!(run_team(dtype, instr, c, &SeqFork(w), map) == want, "{dtype:?} {instr:?} {c:?} {map:?}: seq");
					assert!(
						run_team(dtype, instr, c, &ScopeFork(w), map) == want,
						"{dtype:?} {instr:?} {c:?} {map:?}: threads"
					);
					assert!(run_scratch(dtype, instr, c, &ScopeFork(w)) == want, "{dtype:?} {instr:?} {c:?} {map:?}: scratch");
				}
			}
		}
	}
}

/// `gemm_team_scratch` is `gemm_packing_bytes` plus the header (63 + 64 + m + n bytes), no
/// per-member storage, empty for empty shapes, and well under one L3 for `64 x 64 x 64`.
/// One storage per domain sized by `gemm_team_scratch_bound` of the largest product serves
/// `gemm_team` for every smaller product of the list, including ones whose exact request differs
/// in either direction, with `gemm_with_scratch`'s output bit for bit (#37, #47).
#[test]
fn one_bound_sized_storage_serves_every_smaller_product() {
	let (big_m, big_n, big_k) = (256, 320, 1023);
	let smaller = [
		case(256, 256, 128),
		case(64, 64, 513),
		case(64, 64, 514),
		case(100, 100, 257),
		case(256, 320, 1023),
		case(37, 91, 600),
		case(1, 1, 1),
	];
	for instr in instrs() {
		for dtype in DTYPES {
			let bound = gemm_team_scratch_bound(dtype, instr, big_m, big_n, big_k, 2);
			assert_eq!(bound.per_member, 0);
			for c in smaller {
				let exact = gemm_team_scratch(dtype, instr, c.m, c.n, c.k, 2).per_domain;
				assert!(
					bound.per_domain >= exact,
					"{dtype:?} {instr:?} {c:?}: bound {} < exact {exact}",
					bound.per_domain
				);
				let want = run_scratch(dtype, instr, c, &ScopeFork(4));
				for map in [&[0usize, 0, 0, 0][..], &[0, 1, 0, 1]] {
					let got = run_team_sized(dtype, instr, c, &ScopeFork(4), map, bound.per_domain);
					assert_eq!(got, want, "{dtype:?} {instr:?} {c:?} map {map:?}");
				}
			}
		}
	}
}

#[test]
fn team_scratch_follows_the_shape() {
	for instr in [InstrSet::Avx256, InstrSet::Avx512] {
		for dtype in DTYPES {
			assert_eq!(gemm_team_scratch(dtype, instr, 0, 64, 64, 4), TeamScratch::EMPTY);
			assert_eq!(gemm_team_scratch(dtype, instr, 64, 64, 0, 4), TeamScratch::EMPTY);
			for (m, n, k) in [(64, 64, 64), (100, 7, 33), (4096, 4096, 4096)] {
				let req = gemm_team_scratch(dtype, instr, m, n, k, 8);
				assert_eq!(req.per_domain, gemm_packing_bytes(dtype, instr, m, n, k) + 63 + 64 + m + n);
				assert_eq!(req.per_member, 0);
				assert_eq!(req, gemm_team_scratch(dtype, instr, m, n, k, 1));
			}
			assert!(gemm_team_scratch(dtype, instr, 64, 64, 64, 4).per_domain < 1 << 20);
		}
	}
	let a = TeamScratch { per_domain: 5, per_member: 0 };
	let b = TeamScratch { per_domain: 3, per_member: 2 };
	assert_eq!(a.or(b), TeamScratch { per_domain: 5, per_member: 2 });
}

fn expect_panic_before_write(map: Vec<DomainSlot>, n_domains: usize, short: bool, width: usize) {
	let Some(&instr) = instrs().first() else { return };
	let c = case(64, 64, 64);
	let dtype = DType::F64;
	let req = gemm_team_scratch(dtype, instr, c.m, c.n, c.k, 0);
	let len = if short { req.per_domain - 1 } else { req.per_domain };
	let mut store: Vec<Vec<MaybeUninit<u8>>> = (0..n_domains).map(|_| vec![MaybeUninit::new(0u8); len]).collect();
	let mut ops = Operands::new(dtype, c);
	let before = ops.dst.clone();
	let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
		let mut per_domain: Vec<&mut [MaybeUninit<u8>]> = store.iter_mut().map(|v| v.as_mut_slice()).collect();
		// SAFETY: the operand buffers match `c`; the map is malformed on purpose and must be
		// rejected before anything is written.
		unsafe {
			gemm_team(
				dtype,
				IType::U64,
				instr,
				c.m,
				c.n,
				c.k,
				ops.dst.as_mut_ptr().cast(),
				1,
				c.m as isize,
				std::ptr::null(),
				std::ptr::null(),
				DstKind::Full,
				Accum::Replace,
				ops.lhs.as_ptr().cast(),
				1,
				c.m as isize,
				false,
				std::ptr::null(),
				0,
				ops.rhs.as_ptr().cast(),
				1,
				c.k as isize,
				false,
				ops.alpha.as_ptr().cast(),
				&SeqFork(width),
				&map,
				&mut per_domain,
			);
		}
	}));
	assert!(r.is_err(), "{map:?} short={short}: no panic");
	assert!(ops.dst == before, "{map:?}: dst written before the panic");
}

#[test]
fn malformed_maps_and_short_storage_panic_before_writing() {
	let s = |domain, rank, width| DomainSlot { domain, rank, width };
	// wrong length
	expect_panic_before_write(vec![s(0, 0, 2), s(0, 1, 2)], 1, false, 3);
	// domain out of range
	expect_panic_before_write(vec![s(0, 0, 1), s(1, 0, 1)], 1, false, 2);
	// rank >= width
	expect_panic_before_write(vec![s(0, 0, 2), s(0, 2, 2)], 1, false, 2);
	// member count differs from the width the members give
	expect_panic_before_write(vec![s(0, 0, 3), s(0, 1, 3)], 1, false, 2);
	// short storage
	expect_panic_before_write(vec![s(0, 0, 1), s(1, 0, 1)], 2, true, 2);
}

/// An 8x8x0 f64 `Replace` product, for each instruction set the host has: `gemm_team_scratch`
/// returns `TeamScratch::EMPTY`, and `gemm_team` on that empty storage writes `dst` bit for bit
/// as the depth-0 `gemm_with_scratch` call does, for a team of width 4 and for width 1, with the
/// storage canaries intact, instead of panicking on the domain header.
#[test]
fn zero_depth_replace_matches_gemm_with_scratch_bit_for_bit() {
	const M: usize = 8;
	const N: usize = 8;
	let start: Vec<f64> = (0..M * N).map(|i| i as f64 + 1.0).collect();
	let lhs = [0.0f64; 1];
	let rhs = [0.0f64; 1];
	let alpha = [2.0f64];
	for instr in instrs() {
		let req = gemm_team_scratch(DType::F64, instr, M, N, 0, 0);
		assert_eq!(req, TeamScratch::EMPTY, "{instr:?}");

		let mut want = start.clone();
		let mut scratch = vec![0u8; MilliScratch::required(M, N)];
		// SAFETY: `want` is an M x N column-major f64 matrix; depth 0 reads no operand.
		unsafe {
			gemm_with_scratch(
				DType::F64,
				IType::U64,
				instr,
				M,
				N,
				0,
				want.as_mut_ptr().cast(),
				1,
				M as isize,
				std::ptr::null(),
				std::ptr::null(),
				DstKind::Full,
				Accum::Replace,
				lhs.as_ptr().cast(),
				1,
				M as isize,
				false,
				std::ptr::null(),
				0,
				rhs.as_ptr().cast(),
				1,
				0,
				false,
				alpha.as_ptr().cast(),
				&SeqFork(4),
				MilliScratch::new(&mut scratch),
			);
		}
		// The reference is what this ISA's depth-0 `Replace` writes; it is not pinned to +0.0
		// here (the AVX2 path differs), only printed so CI logs show it.
		eprintln!("{instr:?}: depth-0 Replace reference = {want:?}");

		for (width, map) in [(4usize, &[0usize, 0, 0, 0][..]), (1, &[0][..])] {
			let mut got = start.clone();
			let mut store = Guarded::new(req.per_domain, 0xD0);
			let slots = slots(map);
			{
				let mut per_domain: Vec<&mut [MaybeUninit<u8>]> = vec![store.payload()];
				// SAFETY: `got` is an M x N column-major f64 matrix; depth 0 reads no operand;
				// `slots` is a valid one-domain map.
				unsafe {
					gemm_team(
						DType::F64,
						IType::U64,
						instr,
						M,
						N,
						0,
						got.as_mut_ptr().cast(),
						1,
						M as isize,
						std::ptr::null(),
						std::ptr::null(),
						DstKind::Full,
						Accum::Replace,
						lhs.as_ptr().cast(),
						1,
						M as isize,
						false,
						std::ptr::null(),
						0,
						rhs.as_ptr().cast(),
						1,
						0,
						false,
						alpha.as_ptr().cast(),
						&SeqFork(width),
						&slots,
						&mut per_domain,
					);
				}
			}
			store.check(&format!("{instr:?} width {width}"));
			let got_bits: Vec<u64> = got.iter().map(|x| x.to_bits()).collect();
			let want_bits: Vec<u64> = want.iter().map(|x| x.to_bits()).collect();
			assert_eq!(got_bits, want_bits, "{instr:?} width {width}");
		}
	}
}

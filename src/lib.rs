#![allow(non_upper_case_globals)]
#![allow(dead_code, unused_variables)]

const M: usize = 4;
const N: usize = 32;

#[cfg(test)]
fn has_avx512() -> bool {
	std::arch::is_x86_feature_detected!("avx512f")
}
// Depth at which the classical kernel scales and commits each partial product.
const DEPTH_BLOCK: usize = 512;

use core::cell::RefCell;
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use cache::CACHE_INFO;

/// Run-time packing policy for operand A or B: `Auto` keeps the crate's shape rule,
/// `Always` packs that operand, `Never` leaves it unpacked where the microkernel can read it.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum PackPolicy {
	/// Use the built-in shape rule (unchanged default).
	#[default]
	Auto,
	/// Pack the operand on every product.
	Always,
	/// Do not pack the operand. For A this falls back to packing when the operand is not unit
	/// stride or a diagonal vector is present; [`UsedSettings`] reports that fallback.
	Never,
}

/// Process-wide run-time overrides for operand packing and cache blocking (#41).
///
/// All fields default to `Auto`/`None`, which is bit-for-bit the built-in behaviour. Blocking
/// values (`kc`, `mc`, `nc`, `mf`, `nf`) are positive element counts; `None` keeps the automatic
/// value. `kc` is the contraction depth block (default 512), `mc`/`nc` replace the innermost
/// macro row/column block of the serial [`plan_chunks`] hierarchy (rounded to a multiple of
/// `mr`/`nr`; parallel execution rejects these overrides), and `mf`/`nf` replace the
/// parallel job-grid factors of the rayon path. `Some(0)` is rejected by [`set_overrides`].
///
/// Set them programmatically with [`set_overrides`], or through the environment variables
/// `PRIVATE_GEMM_X86_PACK_A` / `_PACK_B` (`auto`, `always`, `never`) and
/// `PRIVATE_GEMM_X86_KC` / `_MC` / `_NC` / `_MF` / `_NF` (positive integers), which are read
/// once per process on first use and can be pre-read by [`init`]. A later [`set_overrides`]
/// overrides the environment values. Setting any of `pack_a`, `pack_b`, `kc`, `mc` or `nc`
/// bypasses the specialized single-thread AVX2 packed f64/f32 drivers so the override applies to
/// the general driver; `mf`/`nf` only affect the parallel job grid.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GemmOverrides {
	pub pack_a: PackPolicy,
	pub pack_b: PackPolicy,
	pub kc: Option<usize>,
	pub mc: Option<usize>,
	pub nc: Option<usize>,
	pub mf: Option<usize>,
	pub nf: Option<usize>,
}

/// The values that a product actually used, as reported by [`last_used`] (#41).
///
/// `pack_a_fallback` is true when `pack_a = Never` was requested but the operand could not be
/// read unpacked (non-unit stride or a diagonal vector), so it was packed anyway. `kc`, `mc`,
/// `nc`, `mf` and `nf` are the effective values; `mc`/`nc` are `0` only on the specialized
/// single-thread AVX2 packed f64/f32 driver, which owns its own blocking.
/// The packing booleans describe the first depth block; the mixed flags indicate a different
/// decision in a later block.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct UsedSettings {
	pub pack_a: bool,
	pub pack_b: bool,
	pub pack_a_fallback: bool,
	/// Whether depth blocks made different packing decisions for A.
	pub pack_a_mixed: bool,
	/// Whether depth blocks made different packing decisions for B.
	pub pack_b_mixed: bool,
	pub kc: usize,
	pub mc: usize,
	pub nc: usize,
	pub mf: usize,
	pub nf: usize,
}

const OV_UNINIT: u8 = 0;
const OV_DEFAULT: u8 = 1;
const OV_ACTIVE: u8 = 2;

static OV_STATE: AtomicU8 = AtomicU8::new(OV_UNINIT);
static OV_SETTINGS: std::sync::OnceLock<std::sync::Mutex<GemmOverrides>> = std::sync::OnceLock::new();

thread_local! {
	static LAST_USED: core::cell::Cell<UsedSettings> = const {
		core::cell::Cell::new(UsedSettings {
			pack_a: false,
			pack_b: false,
			pack_a_fallback: false,
			pack_a_mixed: false,
			pack_b_mixed: false,
			kc: 0,
			mc: 0,
			nc: 0,
			mf: 0,
			nf: 0,
		})
	};
}

fn overrides_active(o: &GemmOverrides) -> bool {
	o.pack_a != PackPolicy::Auto
		|| o.pack_b != PackPolicy::Auto
		|| o.kc.is_some()
		|| o.mc.is_some()
		|| o.nc.is_some()
		|| o.mf.is_some()
		|| o.nf.is_some()
}

fn serial_overrides_active(o: &GemmOverrides) -> bool {
	o.pack_a != PackPolicy::Auto || o.pack_b != PackPolicy::Auto || o.kc.is_some() || o.mc.is_some() || o.nc.is_some()
}

fn kc_block_for(o: &GemmOverrides, l2_elems: usize) -> usize {
	// plan_chunks needs l2_r >= 2 to round nested chunks; a huge kc must not divide that to zero.
	let max_kc = (l2_elems / 128).max(1).saturating_mul(64);
	o.kc.unwrap_or(DEPTH_BLOCK).min(max_kc.max(64))
}

fn parse_pack_policy(s: &str) -> Option<PackPolicy> {
	match s.to_ascii_lowercase().as_str() {
		"auto" => Some(PackPolicy::Auto),
		"always" => Some(PackPolicy::Always),
		"never" => Some(PackPolicy::Never),
		_ => None,
	}
}

fn parse_positive_usize(s: &str) -> Option<usize> {
	s.trim().parse::<usize>().ok().filter(|&v| v > 0)
}

fn read_override_env<T>(name: &str, parse: fn(&str) -> Option<T>) -> Option<T> {
	match std::env::var(name) {
		Ok(value) => Some(parse(&value).unwrap_or_else(|| panic!("invalid {name}: {value:?}"))),
		Err(std::env::VarError::NotPresent) => None,
		Err(std::env::VarError::NotUnicode(_)) => panic!("invalid {name}: not Unicode"),
	}
}

fn ensure_override_env() -> &'static std::sync::Mutex<GemmOverrides> {
	OV_SETTINGS.get_or_init(|| {
		let pack = |name| read_override_env(name, parse_pack_policy).unwrap_or_default();
		let num = |name| read_override_env(name, parse_positive_usize);
		let ov = GemmOverrides {
			pack_a: pack("PRIVATE_GEMM_X86_PACK_A"),
			pack_b: pack("PRIVATE_GEMM_X86_PACK_B"),
			kc: num("PRIVATE_GEMM_X86_KC"),
			mc: num("PRIVATE_GEMM_X86_MC"),
			nc: num("PRIVATE_GEMM_X86_NC"),
			mf: num("PRIVATE_GEMM_X86_MF"),
			nf: num("PRIVATE_GEMM_X86_NF"),
		};
		OV_STATE.store(if overrides_active(&ov) { OV_ACTIVE } else { OV_DEFAULT }, Ordering::Release);
		std::sync::Mutex::new(ov)
	})
}

/// Set the process-wide packing and blocking overrides (#41).
///
/// Caller-owned scratch and packing size queries must use the same settings as the product
/// call. Coordinate any concurrent changes with the query and the call.
///
/// # Panics
///
/// If any numeric override is `Some(0)`; use `None` for the automatic value.
pub fn set_overrides(overrides: GemmOverrides) {
	assert!(overrides.kc != Some(0), "kc override must be positive or None");
	assert!(overrides.mc != Some(0), "mc override must be positive or None");
	assert!(overrides.nc != Some(0), "nc override must be positive or None");
	assert!(overrides.mf != Some(0), "mf override must be positive or None");
	assert!(overrides.nf != Some(0), "nf override must be positive or None");
	let mutex = ensure_override_env();
	let mut guard = mutex.lock().unwrap();
	*guard = overrides;
	OV_STATE.store(if overrides_active(&overrides) { OV_ACTIVE } else { OV_DEFAULT }, Ordering::Release);
}

/// The process-wide overrides currently in effect (#41).
pub fn overrides() -> GemmOverrides {
	match OV_STATE.load(Ordering::Acquire) {
		OV_DEFAULT => GemmOverrides::default(),
		OV_ACTIVE => *ensure_override_env().lock().unwrap(),
		_ => {
			let mutex = ensure_override_env();
			if OV_STATE.load(Ordering::Acquire) == OV_DEFAULT {
				GemmOverrides::default()
			} else {
				*mutex.lock().unwrap()
			}
		},
	}
}

/// The packing and blocking values actually used by the last product on the calling thread (#41).
pub fn last_used() -> UsedSettings {
	LAST_USED.with(|c| c.get())
}

fn record_packed_driver(depth: usize, kc_block: usize) {
	LAST_USED.with(|c| {
		c.set(UsedSettings {
			pack_a: true,
			pack_b: true,
			pack_a_fallback: false,
			pack_a_mixed: false,
			pack_b_mixed: false,
			kc: Ord::min(depth, kc_block),
			mc: 0,
			nc: 0,
			mf: 1,
			nf: 1,
		})
	});
}

/// The one way Rust calls into the generated assembly: the indirect call, then `vzeroupper`.
///
/// The kernels use `ymm`/`zmm` registers and return with the upper vector state dirty; left that
/// way, legacy-SSE code that runs next on the thread (compiled scalar `f64`) pays a false
/// dependency on every destination (#31). The registers are dead after the call (the callers list
/// them as clobbered), so clearing here loses nothing and costs one instruction per call. The
/// call chains inside the generated code are not touched. `tests/vector_state.rs` fails if this
/// macro loses its `vzeroupper`, or if an indirect call appears in `src/` outside it.
macro_rules! call_kernel {
	($($operands:tt)*) => {
		core::arch::asm! {
			"call r10",
			"vzeroupper",
			$($operands)*
		}
	};
}
// end call_kernel

include!(concat!(env!("OUT_DIR"), "/asm.rs"));

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct Position {
	pub row: usize,
	pub col: usize,
}

mod cache;
mod packed_avx2;
/// Benchmark-only probe for RHS (`pack_b`) packing (`--features bench-probe`).
/// Exists for external timing only and is not a performance contract or part of the public API.
#[cfg(feature = "bench-probe")]
pub mod bench_probe;
/// Benchmark-only access to private kernels (`--features bench-internals`). Not part of the API.
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod bench_internals {
	pub use crate::packed_avx2::bench::*;

	/// Number of participants that entered the strip-claim loop since the last reset.
	/// Test hook for the default wide-only strip rule; only with `bench-internals`.
	pub fn strip_claim_uses() -> usize {
		crate::STRIP_CLAIM_USES.load(core::sync::atomic::Ordering::SeqCst)
	}

	/// Reset the counter returned by [`strip_claim_uses`].
	pub fn reset_strip_claim_uses() {
		crate::STRIP_CLAIM_USES.store(0, core::sync::atomic::Ordering::SeqCst);
	}

	/// True when the AVX-512 f64 asm microkernels can run on this CPU.
	pub fn avx512_available() -> bool {
		std::arch::is_x86_feature_detected!("avx512f")
	}

	/// One AVX-512 f64 tile as `gemm_impl` calls it (single `millikernel_colmajor` call, no
	/// packing): `wide = false` is the 48 x 4 kernel, `true` the 24 x 8 kernel `gemm_impl` uses
	/// when `nrows <= 48`. `lhs` is column-major with leading dimension `mr`, `rhs` column-major
	/// with leading dimension `depth`, `dst` column-major with leading dimension `mr`. `m <= mr`
	/// and `n <= nr` give the fringe. `accumulate` adds into `dst` instead of replacing it.
	///
	/// # Safety
	/// AVX-512F must be available; the buffers must hold `mr*depth`, `depth*nr` and `mr*nr` f64.
	pub unsafe fn avx512_tile(wide: bool, m: usize, n: usize, depth: usize, lhs: *const f64, rhs: *const f64, dst: *mut f64, accumulate: bool) {
		let (mk, mr, nr) = if wide {
			(crate::F64_SIMD512x8[7], 24usize, 8usize)
		} else {
			(crate::F64_SIMD512x4[3], 48, 4)
		};
		let sizeof = 8isize;
		let alpha = 1.0f64;
		let mut pos = crate::Position { row: 0, col: 0 };
		crate::millikernel_colmajor(
			mk,
			crate::F64_SIMDpack_512[0],
			mr,
			nr,
			8,
			lhs.cast(),
			lhs.cast_mut().cast(),
			rhs.cast(),
			rhs.cast_mut().cast(),
			m,
			n,
			&mut crate::MillikernelInfo {
				lhs_rs: mr as isize * sizeof,
				packed_lhs_rs: mr as isize * sizeof,
				rhs_cs: nr as isize * sizeof * depth as isize,
				packed_rhs_cs: nr as isize * sizeof * depth as isize,
				micro: crate::MicrokernelInfo {
					flags: if accumulate { crate::FLAGS_ACCUM } else { 0 },
					depth,
					lhs_rs: sizeof,
					lhs_cs: mr as isize * sizeof,
					rhs_rs: sizeof,
					rhs_cs: depth as isize * sizeof,
					alpha: (&raw const alpha).cast(),
					ptr: dst.cast(),
					rs: sizeof,
					cs: mr as isize * sizeof,
					row_idx: core::ptr::null(),
					col_idx: core::ptr::null(),
					diag_ptr: core::ptr::null(),
					diag_stride: 0,
				},
			},
			&mut pos,
		)
	}
}
mod packed_avx2_f32;

/// Runs the process-wide cache probe now instead of inside the first product (faer#232).
///
/// The probe is a `OnceLock`, so this is cheap and idempotent, and later products do not repeat
/// it. A program that would rather pay it at start-up than inside its first parallel region
/// calls this first; nothing else has to call it.
///
/// With the `rayon` feature it also reads the `PRIVATE_GEMM_X86_STRIP_CLAIM` (#13, #71) and
/// `PRIVATE_GEMM_X86_NUMA` switches once, so the first parallel product does not read the
/// environment (which allocates) either.
#[inline]
pub fn init() {
	cache::init();
	ensure_override_env();
	#[cfg(feature = "rayon")]
	strip_claim_enabled();
	#[cfg(feature = "rayon")]
	numa_placement_enabled();
}

/// Whether the strip claim (#13, #71) is on: unless `PRIVATE_GEMM_X86_STRIP_CLAIM=0` was in
/// the environment at the first call in this process.
#[cfg(feature = "rayon")]
fn strip_claim_enabled() -> bool {
	static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
	*ENABLED.get_or_init(|| std::env::var_os("PRIVATE_GEMM_X86_STRIP_CLAIM").is_none_or(|v| v != "0"))
}

#[cfg(feature = "bench-internals")]
#[derive(Copy, Clone, PartialEq, Eq)]
enum StripOverride {
	None,
	All,
	First,
}

/// The `bench-internals` `GEMM_71_STRIPS` mode, read once per process.
#[cfg(feature = "bench-internals")]
fn strip_override() -> StripOverride {
	static MODE: std::sync::OnceLock<StripOverride> = std::sync::OnceLock::new();
	*MODE.get_or_init(|| match std::env::var("GEMM_71_STRIPS").as_deref() {
		Ok("all") => StripOverride::All,
		Ok("first") => StripOverride::First,
		_ => StripOverride::None,
	})
}

#[cfg(feature = "bench-internals")]
static STRIP_CLAIM_USES: AtomicUsize = AtomicUsize::new(0);

/// The largest NUMA node id the placement bitsets represent.
const NUMA_MAX_NODES: usize = 1024;
const NUMA_MASK_WORDS: usize = NUMA_MAX_NODES / 64;
/// The stripe size used for first touch: one transparent huge page on Linux/x86-64.
const NUMA_STRIPE_BYTES: usize = 2 * 1024 * 1024;
const NUMA_PAGE_BYTES: usize = 4096;
/// A product without a fork keeps a buffer that was placed on at most this many nodes. Measured on
/// 4 nodes (2 x Xeon Platinum 9242): the next fork is faster in the kept buffer than in a new one
/// over 1 and 2 nodes, but over 4 nodes it can take 1.65 times as long.
const NUMA_KEEP_MAX_NODES: u32 = 2;

/// Stripe `stripe` belongs to `nodes[stripe % nodes.len()]`. `nodes` is the sorted ascending list
/// of the fork's distinct NUMA node ids, so the choice is deterministic and independent of the
/// order in which the fork starts its members.
#[inline]
fn numa_stripe_node(stripe: usize, nodes: &[u32]) -> u32 {
	nodes[stripe % nodes.len()]
}

/// Whether a product without a fork keeps a buffer that was placed on the nodes of `mask`.
#[inline]
fn numa_keeps_placed(mask: &[u64; NUMA_MASK_WORDS]) -> bool {
	mask.iter().map(|word| word.count_ones()).sum::<u32>() <= NUMA_KEEP_MAX_NODES
}

/// Linux `mbind(2)` treats `maxnode` as one past the highest node id plus one more: the kernel
/// decrements it before reading the bitset, so node id `n` requires `maxnode >= n + 2` (verified
/// against the kernel syscall: with node 0 set, `maxnode = 1` is `EINVAL`, `maxnode = 2` succeeds).
#[inline]
fn mbind_maxnode(max_node: usize) -> usize {
	max_node.saturating_add(2)
}

/// Collect the set bits of `mask` as ascending node ids in `out`; returns how many were written.
fn numa_collect_nodes(mask: &[u64; NUMA_MASK_WORDS], out: &mut [u32]) -> usize {
	let mut n = 0;
	for (word_idx, &word) in mask.iter().enumerate() {
		let mut bits = word;
		while bits != 0 {
			let bit = bits.trailing_zeros() as usize;
			let id = word_idx * 64 + bit;
			if id < NUMA_MAX_NODES && n < out.len() {
				out[n] = id as u32;
				n += 1;
			}
			bits &= bits - 1;
		}
	}
	n
}

/// Whether deterministic NUMA placement of the thread-local packing buffer is active: only on
/// Linux hosts with more than one NUMA node, unless `PRIVATE_GEMM_X86_NUMA=0` was in the
/// environment at the first call in this process. Off Linux and on a single-node host this is
/// false and the packing buffer behaves exactly as before.
fn numa_placement_enabled() -> bool {
	static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
	*ENABLED.get_or_init(|| {
		if std::env::var_os("PRIVATE_GEMM_X86_NUMA").is_some_and(|v| v == "0") {
			return false;
		}
		#[cfg(target_os = "linux")]
		{
			linux_numa_multi_node_host()
		}
		#[cfg(not(target_os = "linux"))]
		{
			false
		}
	})
}

#[cfg(target_os = "linux")]
fn linux_numa_multi_node_host() -> bool {
	// `/sys/devices/system/node` lists one `nodeN` directory per online NUMA node.
	let Ok(entries) = std::fs::read_dir("/sys/devices/system/node") else {
		return false;
	};
	let mut count = 0usize;
	for entry in entries.flatten() {
		let name = entry.file_name();
		let Some(name) = name.to_str() else {
			continue;
		};
		let Some(rest) = name.strip_prefix("node") else {
			continue;
		};
		if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
			count += 1;
		}
	}
	count > 1
}

/// The NUMA node the calling thread is running on, or `None` when the kernel cannot tell us.
#[cfg(target_os = "linux")]
#[inline]
fn linux_numa_current_node() -> Option<u32> {
	let mut cpu: libc::c_uint = 0;
	let mut node: libc::c_uint = 0;
	// SAFETY: `getcpu` writes through the two valid pointers; the third argument is an optional
	// cache pointer and may be null. It reads nothing from user memory.
	let rc = unsafe {
		libc::syscall(
			libc::SYS_getcpu,
			&mut cpu as *mut libc::c_uint,
			&mut node as *mut libc::c_uint,
			core::ptr::null_mut::<libc::c_void>(),
		)
	};
	if rc == 0 && (node as usize) < NUMA_MAX_NODES {
		Some(node)
	} else {
		None
	}
}

/// Ready the calling thread's packing buffer for a product: placed on the NUMA nodes of a fork on a
/// host with more than one node. Any other product takes the buffer as it is, unless it was placed
/// on more than [`NUMA_KEEP_MAX_NODES`] nodes, and gets ordinary page-aligned storage where that
/// is too small.
fn place_packing_for_fork(storage: &mut AlignedMem, pages: usize, fork: Option<&dyn Fork>, n_threads: usize) {
	let _ = (fork, n_threads);
	#[cfg(all(target_os = "linux", feature = "rayon"))]
	if let Some(fork) = fork.filter(|_| n_threads > 1 && pages != 0 && numa_placement_enabled()) {
		linux_numa_place(storage, pages, fork);
		// Where the nodes cannot be read nothing is placed, and there may be no buffer yet.
		if storage.capacity() >= pages {
			return;
		}
	}
	storage.ensure_pages(pages);
}

/// Place the buffer on the NUMA nodes the fork's participants run on, deterministically: the
/// distinct nodes are sorted ascending and the 2 MiB stripes belong to that list in turn (`stripe s
/// -> nodes[s % n]`). A buffer placed for the same nodes is used as it is: the policy stays with
/// the mapping. Otherwise the packing contents are not worth moving, so a new mapping is bound to
/// the nodes (`MPOL_BIND`) and then first-touched, each stripe by a member on its node. Touching
/// first and migrating afterwards is not an alternative: `move_pages` and `mbind` with
/// `MPOL_MF_MOVE` can take milliseconds even when no page has to move.
///
/// Placement is best effort. Where `mbind` is refused, first touch alone decides, and the next
/// product asks again on the same mapping: that costs one system call and moves nothing. Once it
/// succeeds, automatic NUMA balancing leaves the pages where they are. A stripe that no member
/// touches, because an unpinned member changed its node, gets its pages from the members that pack
/// it.
#[cfg(all(target_os = "linux", feature = "rayon"))]
fn linux_numa_place(storage: &mut AlignedMem, pages: usize, fork: &dyn Fork) {
	use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU64};

	// One extra fork run records which distinct NUMA nodes the participants are on. Each
	// participant only sets its own node bit, so the resulting set is independent of arrival
	// order; `numa_collect_nodes` sorts it. Any participant whose node cannot be read or does not
	// fit the bitset aborts the placement instead of homing on a partial node set.
	let found: [AtomicU64; NUMA_MASK_WORDS] = core::array::from_fn(|_| AtomicU64::new(0));
	let discovery_ok = AtomicBool::new(true);
	fork.run(&|_j| match linux_numa_current_node() {
		Some(node) if (node as usize) < NUMA_MAX_NODES => {
			found[node as usize / 64].fetch_or(1u64 << (node as usize % 64), Ordering::Relaxed);
		},
		_ => discovery_ok.store(false, Ordering::Relaxed),
	});
	if !discovery_ok.load(Ordering::Relaxed) {
		return;
	}
	let mut mask = [0u64; NUMA_MASK_WORDS];
	for (word, found) in mask.iter_mut().zip(found.iter()) {
		*word = found.load(Ordering::Relaxed);
	}
	let mut nodes_buf = [0u32; NUMA_MAX_NODES];
	let n_nodes = numa_collect_nodes(&mask, &mut nodes_buf);
	if n_nodes == 0 {
		return;
	}
	let nodes = &nodes_buf[..n_nodes];
	let max_node = nodes[n_nodes - 1] as usize;
	let fresh = storage.capacity() < pages || storage.mask != mask;
	if !fresh && storage.bound {
		return;
	}
	if fresh {
		storage.map_numa_aligned(pages.max(storage.capacity()));
		storage.mask = mask;
	}
	// SAFETY: the range is the live page-aligned mapping; `mask` has 1024 node bits and
	// `mbind_maxnode(max_node)` accounts for the syscall's maxnode convention.
	let rc = unsafe {
		libc::syscall(
			libc::SYS_mbind,
			storage.ptr as *mut libc::c_void,
			storage.bytes as libc::c_ulong,
			libc::MPOL_BIND as libc::c_ulong,
			mask.as_ptr(),
			mbind_maxnode(max_node) as libc::c_ulong,
			0 as libc::c_ulong,
		)
	};
	storage.bound = rc == 0;
	// On one node every member's first touch is on that node already.
	if !fresh || n_nodes == 1 {
		return;
	}
	let (ptr_addr, bytes) = (storage.ptr as usize, storage.bytes);
	let done: [AtomicU8; NUMA_MAX_NODES] = core::array::from_fn(|_| AtomicU8::new(0));
	fork.run(&|_j| {
		let Some(idx) = linux_numa_current_node().and_then(|node| nodes.binary_search(&node).ok()) else {
			return;
		};
		if done[idx].swap(1, Ordering::Relaxed) != 0 {
			return;
		}
		for stripe in (0..bytes / NUMA_STRIPE_BYTES).filter(|&s| numa_stripe_node(s, nodes) == nodes[idx]) {
			for page in 0..NUMA_STRIPE_BYTES / NUMA_PAGE_BYTES {
				// SAFETY: the mapping is `bytes` long, a multiple of the stripe, and nothing else
				// reads or writes it during this fork run.
				unsafe {
					(ptr_addr as *mut u8)
						.add(stripe * NUMA_STRIPE_BYTES + page * NUMA_PAGE_BYTES)
						.write_volatile(0)
				};
			}
		}
	});
}

const FLAGS_ACCUM: usize = 1 << 0;
const FLAGS_CONJ_LHS: usize = 1 << 1;
const FLAGS_CONJ_NEQ: usize = 1 << 2;
const FLAGS_LOWER: usize = 1 << 3;
const FLAGS_UPPER: usize = 1 << 4;
const FLAGS_32BIT_IDX: usize = 1 << 5;
/// Set only by a run-time PackPolicy::Always for A so every millikernel actually copies the
/// panel into the packed buffer even when the microkernel could read it unpacked.
const FLAGS_PACK_A_FORCE: usize = 1 << 6;
const FLAGS_CPLX: usize = 1 << 62;
const FLAGS_ROWMAJOR: usize = 1 << 63;

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct MicrokernelInfo {
	pub flags: usize,
	pub depth: usize,
	pub lhs_rs: isize,
	pub lhs_cs: isize,
	pub rhs_rs: isize,
	pub rhs_cs: isize,
	pub alpha: *const (),

	// dst
	pub ptr: *mut (),
	pub rs: isize,
	pub cs: isize,
	pub row_idx: *const (),
	pub col_idx: *const (),

	// diag
	pub diag_ptr: *const (),
	pub diag_stride: isize,
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct MillikernelInfo {
	pub lhs_rs: isize,
	pub packed_lhs_rs: isize,
	pub rhs_cs: isize,
	pub packed_rhs_cs: isize,
	pub micro: MicrokernelInfo,
}

#[inline(always)]
unsafe fn pack_rhs_imp<T: Copy>(dst: *mut T, src: *const (), depth: usize, stride: usize, nr: usize, rs: isize, cs: isize) {
	for i in 0..depth {
		unsafe {
			let dst = dst.add(i * stride);
			let src = src.byte_offset(i as isize * rs);

			for j in 0..nr {
				let dst = dst.add(j);
				let src = src.byte_offset(j as isize * cs) as *const T;

				*dst = *src;
			}
		}
	}
}

#[inline(never)]
unsafe fn pack_rhs(dst: *mut (), src: *const (), depth: usize, nr: usize, rs: isize, cs: isize, sizeof: usize) {
	if !src.is_null() && !std::ptr::eq(src, dst) {
		unsafe {
			match sizeof {
				4 => pack_rhs_imp(dst as *mut f32, src, depth, nr, nr, rs, cs),
				8 => pack_rhs_imp(dst as *mut [f32; 2], src, depth, nr, nr, rs, cs),
				16 => pack_rhs_imp(dst as *mut [f64; 2], src, depth, nr, nr, rs, cs),
				_ => unreachable!(),
			}
		}
	}
}

/// # Safety
///
/// The selected assembly routine must support the active CPU and match the supplied tile metadata.
/// All pointers it accesses must be valid and aligned for that tile; writable regions must be
/// exclusively accessible.
#[inline(always)]
// Keep the kernel operands, dimensions, strides, and workspace explicit.
#[allow(clippy::too_many_arguments)]
pub unsafe fn call_microkernel(
	microkernel: unsafe extern "C" fn(),
	lhs: *const (),
	packed_lhs: *mut (),

	rhs: *const (),
	packed_rhs: *mut (),

	mut nrows: usize,
	mut ncols: usize,

	micro: &MicrokernelInfo,
	position: &mut Position,
) -> (usize, usize) {
	unsafe {
		call_kernel! {
			in("rax") lhs,
			in("r15") packed_lhs,
			in("rcx") rhs,
			in("rdx") packed_rhs,
			in("rdi") position,
			in("rsi") micro,
			inout("r8") nrows,
			inout("r9") ncols,
			in("r10") microkernel,

			out("zmm0") _,
			out("zmm1") _,
			out("zmm2") _,
			out("zmm3") _,
			out("zmm4") _,
			out("zmm5") _,
			out("zmm6") _,
			out("zmm7") _,
			out("zmm8") _,
			out("zmm9") _,
			out("zmm10") _,
			out("zmm11") _,
			out("zmm12") _,
			out("zmm13") _,
			out("zmm14") _,
			out("zmm15") _,
			out("zmm16") _,
			out("zmm17") _,
			out("zmm18") _,
			out("zmm19") _,
			out("zmm20") _,
			out("zmm21") _,
			out("zmm22") _,
			out("zmm23") _,
			out("zmm24") _,
			out("zmm25") _,
			out("zmm26") _,
			out("zmm27") _,
			out("zmm28") _,
			out("zmm29") _,
			out("zmm30") _,
			out("zmm31") _,
			out("k1") _,
			out("k2") _,
			out("k3") _,
			out("k4") _,
		}
	}
	(nrows, ncols)
}

/// # Safety
///
/// The microkernel and pack routines must be compatible with the CPU and tile layout. The operand,
/// packing, and output pointers must satisfy their alignment, bounds, and aliasing requirements for
/// all visited tiles.
// Keep the kernel operands, dimensions, strides, and workspace explicit.
#[allow(clippy::too_many_arguments)]
pub unsafe fn millikernel_rowmajor(
	microkernel: unsafe extern "C" fn(),
	pack: unsafe extern "C" fn(),
	mr: usize,
	nr: usize,
	sizeof: usize,

	lhs: *const (),
	packed_lhs: *mut (),

	rhs: *const (),
	packed_rhs: *mut (),

	nrows: usize,
	ncols: usize,

	milli: &MillikernelInfo,

	pos: &mut Position,
) {
	let mut rhs = rhs;
	let mut nrows = nrows;
	let mut lhs = lhs;
	let mut packed_lhs = packed_lhs;

	let tril = milli.micro.flags & FLAGS_LOWER != 0;
	let triu = milli.micro.flags & FLAGS_UPPER != 0;
	let rectangular = !tril && !triu;
	let force_pack_lhs =
		!milli.micro.diag_ptr.is_null() || milli.micro.lhs_rs != sizeof as isize || milli.micro.flags & FLAGS_PACK_A_FORCE != 0;

	loop {
		let rs = milli.micro.lhs_rs;
		unsafe {
			let mut rhs = rhs;
			let mut packed_rhs = packed_rhs;
			let mut ncols = ncols;
			let mut lhs = lhs;
			let col = pos.col;

			macro_rules! iter {
                ($($lhs: ident)?) => {{
                    $({
                        let _ = $lhs;
                        if lhs != packed_lhs && !lhs.is_null() && force_pack_lhs {
                            pack_lhs(pack, milli, Ord::min(nrows, mr), packed_lhs, lhs, sizeof);
                            lhs = null();
                        }
                    })*

                    let row_chunk = Ord::min(nrows, mr);
                    let col_chunk = Ord::min(ncols, nr);

                    {
                        let mut rhs = rhs;
                        if rhs != packed_rhs && !rhs.is_null() {
                            pack_rhs(
                                packed_rhs,
                                rhs,
                                milli.micro.depth,
                                col_chunk,
                                milli.micro.rhs_rs,
                                milli.micro.rhs_cs,
                                sizeof,
                            );
                            rhs = null();
                        }


                        if rectangular || (tril && pos.row + row_chunk > pos.col) || (triu && pos.col + col_chunk > pos.row) {
                            call_microkernel(
                                microkernel,
                                lhs,
                                packed_lhs,
                                rhs,
                                packed_rhs,
                                row_chunk,
                                col_chunk,
                                &milli.micro,
                                pos,
                            );
                        } else {
                            if lhs != packed_lhs && !lhs.is_null() {
                                pack_lhs(pack, milli, row_chunk, packed_lhs, lhs, sizeof);
                            }
                        }
                    }

                    pos.col += col_chunk;
                    ncols -= col_chunk;
                    if ncols == 0 {
                        pos.row += row_chunk;
                        nrows -= row_chunk;
                    }

                    if !rhs.is_null() {
                        rhs = rhs.wrapping_byte_offset(milli.rhs_cs);
                    }
                    packed_rhs = packed_rhs.wrapping_byte_offset(milli.packed_rhs_cs);

                    $(if lhs != packed_lhs {
                        $lhs = null();
                    })?
                }};
            }
			iter!(lhs);
			while ncols > 0 {
				iter!();
			}
			pos.col = col;
		}

		if !lhs.is_null() {
			lhs = lhs.wrapping_byte_offset(milli.lhs_rs);
		}
		packed_lhs = packed_lhs.wrapping_byte_offset(milli.packed_lhs_rs);
		if rhs != packed_rhs {
			rhs = null();
		}

		if nrows == 0 {
			break;
		}
	}
}

/// # Safety
///
/// The microkernel and pack routines must be compatible with the CPU and tile layout. The operand,
/// packing, and output pointers must satisfy their alignment, bounds, and aliasing requirements for
/// all visited tiles.
// Keep the kernel operands, dimensions, strides, and workspace explicit.
#[allow(clippy::too_many_arguments)]
pub unsafe fn millikernel_colmajor(
	microkernel: unsafe extern "C" fn(),
	pack: unsafe extern "C" fn(),
	mr: usize,
	nr: usize,
	sizeof: usize,

	lhs: *const (),
	packed_lhs: *mut (),

	rhs: *const (),
	packed_rhs: *mut (),

	nrows: usize,
	ncols: usize,

	milli: &MillikernelInfo,

	pos: &mut Position,
) {
	let mut lhs = lhs;
	let mut ncols = ncols;
	let mut rhs = rhs;
	let mut packed_rhs = packed_rhs;

	let tril = milli.micro.flags & FLAGS_LOWER != 0;
	let triu = milli.micro.flags & FLAGS_UPPER != 0;
	let rectangular = !tril && !triu;
	let force_pack_lhs =
		!milli.micro.diag_ptr.is_null() || milli.micro.lhs_rs != sizeof as isize || milli.micro.flags & FLAGS_PACK_A_FORCE != 0;

	loop {
		let cs = milli.micro.rhs_cs;
		unsafe {
			let mut lhs = lhs;
			let mut packed_lhs = packed_lhs;
			let mut nrows = nrows;
			let mut rhs = rhs;
			let row = pos.row;

			macro_rules! iter {
                ($($rhs: ident)?) => {{
                    {
                        let mut lhs = lhs;

                        let row_chunk = Ord::min(nrows, mr);
                        let col_chunk = Ord::min(ncols, nr);

                        if lhs != packed_lhs && !lhs.is_null() && force_pack_lhs {
                            pack_lhs(pack, milli, row_chunk, packed_lhs, lhs, sizeof);
                            lhs = null();
                        }

                        $({
                            let _ = $rhs;
                            if rhs != packed_rhs && !rhs.is_null() {
                                pack_rhs(
                                    packed_rhs,
                                    rhs,
                                    milli.micro.depth,
                                    col_chunk,
                                    milli.micro.rhs_rs,
                                    milli.micro.rhs_cs,
                                    sizeof,
                                );
                                rhs = null();
                            }
                        })*
                        if rectangular || (tril && pos.row + row_chunk > pos.col) || (triu && pos.col + col_chunk > pos.row) {
                            call_microkernel(
                                microkernel,
                                lhs,
                                packed_lhs,
                                rhs,
                                packed_rhs,
                                row_chunk,
                                col_chunk,
                                &milli.micro,
                                pos,
                            );
                        } else {
                            if lhs != packed_lhs && !lhs.is_null() {
                                pack_lhs(pack, milli, row_chunk, packed_lhs, lhs, sizeof);
                            }
                        }

                        pos.row += row_chunk;
                        nrows -= row_chunk;
                        if nrows == 0 {
                            pos.col += col_chunk;
                            ncols -= col_chunk;
                        }
                    }

                    if !lhs.is_null() {
                        lhs = lhs.wrapping_byte_offset(milli.lhs_rs);
                    }
                    packed_lhs = packed_lhs.wrapping_byte_offset(milli.packed_lhs_rs);

                    $(if rhs != packed_rhs {
                        $rhs = null();
                    })?
                }};
            }
			iter!(rhs);
			while nrows > 0 {
				iter!();
			}
			pos.row = row;
		}

		if !rhs.is_null() {
			rhs = rhs.wrapping_byte_offset(milli.rhs_cs);
		}
		packed_rhs = packed_rhs.wrapping_byte_offset(milli.packed_rhs_cs);
		if lhs != packed_lhs {
			lhs = null();
		}

		if ncols == 0 {
			break;
		}
	}
}

/// Claim the packing of a shared packed block. `flag`: 0 unclaimed, 1 a job is packing the block,
/// 2 packed. Jobs that share a block (same row block for the lhs, same column block for the rhs)
/// used to test only for 2, so jobs that started together (a lock-step fork-join) all packed the
/// block at once, writing the same cache lines from several threads, which made the first
/// microkernel calls of each job several times slower.
///
/// Returns 2 when the block is packed (read it through the packed pointer; the `Release` store
/// of 2 by the packer pairs with the `Acquire` loads here). Returns anything else when the caller
/// has to do the packing itself, and then must store 2 when done (`packable`: the caller has a
/// source to pack from; without one it never claims and never waits). The packer never waits
/// while it holds the claim, so there is no cycle, and a fork that runs the jobs one after
/// another finds the block packed by the time it gets to the next.
#[inline]
fn claim_pack(flag: &AtomicU8, packable: bool) -> u8 {
	let mut val = flag.load(Ordering::Acquire);
	if val == 0 && packable {
		val = match flag.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire) {
			Ok(_) => 0,
			Err(v) => v,
		};
	}
	while val == 1 && packable {
		core::hint::spin_loop();
		val = flag.load(Ordering::Acquire);
	}
	val
}

/// # Safety
///
/// The kernel and pack routines and buffers must meet the tile layout and CPU requirements.
/// Concurrent participants must use consistent job tables and metadata, distinct participant IDs,
/// and nonoverlapping writes except where coordinated by the job tables.
// Keep the kernel operands, dimensions, strides, and workspace explicit.
#[allow(clippy::too_many_arguments)]
pub unsafe fn millikernel_par(
	thd_id: usize,
	n_threads: usize,

	microkernel_job: &[AtomicU8],
	pack_lhs_job: &[AtomicU8],
	pack_rhs_job: &[AtomicU8],
	finished: &AtomicUsize,
	hyper: usize,

	mr: usize,
	nr: usize,
	sizeof: usize,

	mf: usize,
	nf: usize,

	microkernel: unsafe extern "C" fn(),
	pack: unsafe extern "C" fn(),

	lhs: *const (),
	packed_lhs: *mut (),

	rhs: *const (),
	packed_rhs: *mut (),

	nrows: usize,
	ncols: usize,

	milli: &MillikernelInfo,

	pos: Position,
	tall: bool,
) {
	let n_threads0 = nrows.div_ceil(mf * mr);
	let n_threads1 = ncols.div_ceil(nf * nr);

	let thd_id0 = thd_id % (n_threads0);
	let thd_id1 = thd_id / (n_threads0);

	let tril = milli.micro.flags & FLAGS_LOWER != 0;
	let triu = milli.micro.flags & FLAGS_UPPER != 0;
	let rectangular = !tril && !triu;
	let force_pack_lhs =
		!milli.micro.diag_ptr.is_null() || milli.micro.lhs_rs != sizeof as isize || milli.micro.flags & FLAGS_PACK_A_FORCE != 0;

	let i = mf * thd_id0;
	let j = nf * thd_id1;

	let colmajor = !tall;

	for ij in 0..mf * nf {
		let (i, j) = if colmajor {
			(i + ij % mf, j + ij / mf)
		} else {
			(i + ij / nf, j + ij % nf)
		};

		let row = Ord::min(nrows, i * mr);
		let col = Ord::min(ncols, j * nr);

		let row_chunk = Ord::min(nrows - row, mr);
		let col_chunk = Ord::min(ncols - col, nr);

		if row_chunk == 0 || col_chunk == 0 {
			continue;
		}

		let packed_lhs = packed_lhs.wrapping_byte_offset(milli.packed_lhs_rs * i as isize);
		let packed_rhs = packed_rhs.wrapping_byte_offset(milli.packed_rhs_cs * j as isize);

		let mut lhs = lhs;
		let mut rhs = rhs;

		{
			if !lhs.is_null() {
				lhs = lhs.wrapping_byte_offset(milli.lhs_rs * i as isize);
			}

			if lhs != packed_lhs {
				let val = claim_pack(&pack_lhs_job[i], !lhs.is_null());

				if val == 2 {
					lhs = null();
				}
			}
		}

		{
			if !rhs.is_null() {
				rhs = rhs.wrapping_byte_offset(milli.rhs_cs * j as isize);
			}
			if rhs != packed_rhs {
				let val = claim_pack(&pack_rhs_job[j], !rhs.is_null());

				if val == 2 {
					rhs = null();
				}
			}

			unsafe {
				if lhs != packed_lhs && !lhs.is_null() && force_pack_lhs {
					pack_lhs(pack, milli, row_chunk, packed_lhs, lhs, sizeof);

					lhs = null();
					pack_lhs_job[i].store(2, Ordering::Release);
				}
				if rhs != packed_rhs && !rhs.is_null() {
					pack_rhs(
						packed_rhs,
						rhs,
						milli.micro.depth,
						col_chunk,
						milli.micro.rhs_rs,
						milli.micro.rhs_cs,
						sizeof,
					);
					rhs = null();
					pack_rhs_job[j].store(2, Ordering::Release);
				}

				if rectangular || (tril && row + pos.row + row_chunk > col + pos.col) || (triu && col + pos.col + col_chunk > row + pos.row) {
					call_microkernel(
						microkernel,
						lhs,
						packed_lhs,
						rhs,
						packed_rhs,
						row_chunk,
						col_chunk,
						&milli.micro,
						&mut Position {
							row: row + pos.row,
							col: col + pos.col,
						},
					);
				} else {
					if lhs != packed_lhs && !lhs.is_null() {
						pack_lhs(pack, milli, row_chunk, packed_lhs, lhs, sizeof);
					}
				}
			}

			if !lhs.is_null() && lhs != packed_lhs {
				pack_lhs_job[i].store(2, Ordering::Release);
			}
			if !rhs.is_null() && rhs != packed_rhs {
				pack_rhs_job[j].store(2, Ordering::Release);
			}
		}
	}
}

unsafe fn pack_lhs(pack: unsafe extern "C" fn(), milli: &MillikernelInfo, row_chunk: usize, packed_lhs: *mut (), lhs: *const (), sizeof: usize) {
	unsafe {
		{
			let mut dst_cs = row_chunk;
			call_kernel! {
				in("r10") pack,
				in("rax") lhs,
				in("r15") packed_lhs,
				inout("r8") dst_cs,
				in("rsi") &milli.micro,

				out("zmm0") _,
				out("zmm1") _,
				out("zmm2") _,
				out("zmm3") _,
				out("zmm4") _,
				out("zmm5") _,
				out("zmm6") _,
				out("zmm7") _,
				out("zmm8") _,
				out("zmm9") _,
				out("zmm10") _,
				out("zmm11") _,
				out("zmm12") _,
				out("zmm13") _,
				out("zmm14") _,
				out("zmm15") _,
				out("zmm16") _,
				out("zmm17") _,
				out("zmm18") _,
				out("zmm19") _,
				out("zmm20") _,
				out("zmm21") _,
				out("zmm22") _,
				out("zmm23") _,
				out("zmm24") _,
				out("zmm25") _,
				out("zmm26") _,
				out("zmm27") _,
				out("zmm28") _,
				out("zmm29") _,
				out("zmm30") _,
				out("zmm31") _,
				out("k1") _,
				out("k2") _,
				out("k3") _,
				out("k4") _,
			};

			if milli.micro.lhs_rs != sizeof as isize && milli.micro.lhs_cs != sizeof as isize {
				for j in 0..milli.micro.depth {
					let dst = packed_lhs.byte_add(j * dst_cs);
					let src = lhs.byte_offset(j as isize * milli.micro.lhs_cs);
					let diag_ptr = milli.micro.diag_ptr.byte_offset(j as isize * milli.micro.diag_stride);

					if sizeof == 4 {
						let dst = dst as *mut f32;
						let src = src as *const f32;
						for i in 0..row_chunk {
							let dst = dst.add(i);
							let src = src.byte_offset(i as isize * milli.micro.lhs_rs);

							if diag_ptr.is_null() {
								*dst = *src;
							} else {
								*dst = *src * *(diag_ptr as *const f32);
							}
						}
					} else if sizeof == 16 {
						let dst = dst as *mut [f64; 2];
						let src = src as *const [f64; 2];
						for i in 0..row_chunk {
							let dst = dst.add(i);
							let src = src.byte_offset(i as isize * milli.micro.lhs_rs);

							if diag_ptr.is_null() {
								*dst = *src;
							} else {
								(*dst)[0] = (*src)[0] * *(diag_ptr as *const f64);
								(*dst)[1] = (*src)[1] * *(diag_ptr as *const f64);
							}
						}
					} else {
						if (milli.micro.flags >> 62) & 1 == 1 {
							let dst = dst as *mut [f32; 2];
							let src = src as *const [f32; 2];
							for i in 0..row_chunk {
								let dst = dst.add(i);
								let src = src.byte_offset(i as isize * milli.micro.lhs_rs);

								if diag_ptr.is_null() {
									*dst = *src;
								} else {
									(*dst)[0] = (*src)[0] * *(diag_ptr as *const f32);
									(*dst)[1] = (*src)[1] * *(diag_ptr as *const f32);
								}
							}
						} else {
							let dst = dst as *mut f64;
							let src = src as *const f64;
							for i in 0..row_chunk {
								let dst = dst.add(i);
								let src = src.byte_offset(i as isize * milli.micro.lhs_rs);

								if diag_ptr.is_null() {
									*dst = *src;
								} else {
									*dst = *src * *(diag_ptr as *const f64);
								}
							}
						}
					}
				}
			}
		}
	}
}

/// # Safety
///
/// Implementations must honor the tile, pointer, and stride metadata and access only the
/// operand, packing, and output regions described by the call.
pub unsafe trait Millikernel {
	/// # Safety
	///
	/// The routines must support the CPU and match the tile metadata. Pointers must satisfy
	/// the routines’ alignment, bounds, initialization, and aliasing requirements.
	// Keep the kernel operands, dimensions, strides, and workspace explicit.
	#[allow(clippy::too_many_arguments)]
	unsafe fn call(
		&mut self,

		microkernel: unsafe extern "C" fn(),
		pack: unsafe extern "C" fn(),

		lhs: *const (),
		packed_lhs: *mut (),

		rhs: *const (),
		packed_rhs: *mut (),

		nrows: usize,
		ncols: usize,

		milli: &MillikernelInfo,

		pos: Position,
	);
}

struct Milli {
	mr: usize,
	nr: usize,
	sizeof: usize,
}
const MAX_STACK_DOMAINS: usize = 64;
const CACHE_LINE_BYTES: usize = 64;

#[repr(C, align(64))]
struct CachePaddedAtomicUsize(AtomicUsize);

const _: () = {
	assert!(size_of::<CachePaddedAtomicUsize>() == CACHE_LINE_BYTES);
	assert!(align_of::<CachePaddedAtomicUsize>() == CACHE_LINE_BYTES);
};

#[derive(Copy, Clone)]
struct DomainSlab {
	/// Start of this domain's share of the job range, in participant units: the job range of a
	/// domain is `[n * start / n_threads, n * end / n_threads)`. For [`gemm_with_packing`] this is
	/// the domain's (contiguous) participant range; for [`gemm_team`] it is the prefix count of
	/// participants in lower-indexed domains, so `end - start` is the domain's width.
	start: usize,
	end: usize,
	packed_lhs: *mut (),
	packed_rhs: *mut (),
	/// [`gemm_team`] only (null otherwise): the domain's own 64-byte-aligned header inside its
	/// storage, holding the domain's job counter (`[0, 64)`) and its LHS/RHS pack flags
	/// (`[64, 64 + max_i + max_j)`). The header is initialised inside `Fork::run` by the first
	/// member of the domain to arrive (or by the caller when there are more than
	/// `MAX_SELF_INIT_DOMAINS` domains), never zero-filled ahead of time.
	header: *mut u8,
}

// SAFETY: Each `DomainSlab` holds raw pointers derived from a distinct caller-owned
// `&mut [MaybeUninit<u8>]` slice. Inside `Fork::run`, only the participants of a domain
// access its pointers, coordinated by that domain's `pack_lhs_job` / `pack_rhs_job`
// flags and the fork-join barrier.
unsafe impl Send for DomainSlab {}
unsafe impl Sync for DomainSlab {}

/// The domain structure of a parallel product: one [`DomainSlab`] per domain, plus, for
/// [`gemm_team`], the caller's per-participant map (participants of one domain need not be
/// contiguous). Without `slots`, the slabs' `start..end` are contiguous participant ranges.
#[derive(Copy, Clone)]
struct DomainPlan<'a> {
	slabs: &'a [DomainSlab],
	slots: Option<&'a [DomainSlot]>,
}

/// Bytes at the start of each [`gemm_team`] domain's storage reserved for the domain's job
/// counter (one cache line); its pack flags follow.
const TEAM_COUNTER_BYTES: usize = CACHE_LINE_BYTES;

/// Up to this many [`gemm_team`] domains, each domain's header is initialised by its own first
/// arriving member (a readiness byte per domain on the caller's stack); above it the caller
/// initialises the headers before `Fork::run`.
const MAX_SELF_INIT_DOMAINS: usize = 256;

#[cfg(feature = "rayon")]
struct MilliPar<'a> {
	ov: GemmOverrides,
	#[cfg(feature = "bench-internals")]
	strip_claim: StripClaim,
	mr: usize,
	nr: usize,
	hyper: usize,
	sizeof: usize,

	/// Packed job tables for all domains, borrowed from [`MilliScratch`] when large enough,
	/// else from the allocating fallback in `kernel_with`. Domain `d` owns
	/// `[d * table_stride .. d * table_stride + max_i]` for LHS and
	/// `[d * table_stride + max_i .. d * table_stride + max_i + max_j]` for RHS.
	/// Empty for [`gemm_team`], whose tables live in each domain's header.
	pack_tables: &'a mut [AtomicU8],
	max_i: usize,
	max_j: usize,
	table_stride: usize,
	/// Optional per-domain atomic counters when `num_domains > MAX_STACK_DOMAINS`.
	extra_gtids: Option<&'a mut [CachePaddedAtomicUsize]>,
	/// `None`: single implicit domain `0..n_threads` using the `packed_lhs` / `packed_rhs`
	/// pointers passed to `call`. `Some`: caller-partitioned L3 domains with disjoint slabs.
	domains: Option<DomainPlan<'a>>,
	pack_lhs: bool,
	pack_rhs: bool,
	n_threads: usize,
	/// `None`: fork on spindle's global pool; `Some`: fork on the caller's executor.
	fork: Option<&'a dyn Fork>,
}

#[cfg(feature = "rayon")]
impl MilliPar<'_> {
	/// Run `f(j)` for `j` in `0..n_threads` and wait for all of them.
	fn run(&self, f: &(dyn Fn(usize) + Sync)) {
		match self.fork {
			Some(fork) => fork.run(f),
			None => spindle::for_each_raw(self.n_threads, f),
		}
	}

	fn num_domains(&self) -> usize {
		self.domains.map_or(1, |d| d.slabs.len())
	}
}

/// Participant `participant`'s `(domain index, rank in the domain, domain width)`.
#[cfg(feature = "rayon")]
#[inline]
fn member_of(domains: Option<DomainPlan<'_>>, n_threads: usize, participant: usize) -> (usize, usize, usize) {
	match domains {
		None => (0, participant, n_threads),
		Some(DomainPlan { slots: Some(slots), .. }) => {
			let s = slots[participant];
			(s.domain, s.rank, s.width)
		},
		Some(DomainPlan { slabs, slots: None }) => {
			let idx = if slabs.len() == 1 {
				0
			} else {
				slabs
					.binary_search_by(|d| {
						if participant < d.start {
							core::cmp::Ordering::Greater
						} else if participant >= d.end {
							core::cmp::Ordering::Less
						} else {
							core::cmp::Ordering::Equal
						}
					})
					.expect("gemm_with_packing: participant index out of fork width")
			};
			let d = slabs[idx];
			(idx, participant - d.start, d.end - d.start)
		},
	}
}

#[cfg(feature = "rayon")]
#[inline]
fn domain_info(
	domains: Option<DomainPlan<'_>>,
	n_threads: usize,
	dom_idx: usize,
	fallback_lhs: *mut (),
	fallback_rhs: *mut (),
) -> (usize, usize, *mut (), *mut ()) {
	match domains {
		None => (0, n_threads, fallback_lhs, fallback_rhs),
		Some(domains) => {
			let d = domains.slabs[dom_idx];
			(d.start, d.end, d.packed_lhs, d.packed_rhs)
		},
	}
}

#[cfg(feature = "rayon")]
#[inline]
fn domain_tables(pack_tables: &[AtomicU8], table_stride: usize, max_i: usize, max_j: usize, dom_idx: usize) -> (&[AtomicU8], &[AtomicU8]) {
	let base = dom_idx * table_stride;
	let lhs = &pack_tables[base..base + max_i];
	let rhs = &pack_tables[base + max_i..base + max_i + max_j];
	(lhs, rhs)
}

/// Write a [`gemm_team`] domain header: the job counter at `start` and `max_i + max_j` zero
/// pack flags.
///
/// # Safety
///
/// `header` must be 64-byte aligned and valid for writes of `TEAM_COUNTER_BYTES + max_i + max_j`
/// bytes, with no live reference into that range.
#[cfg(feature = "rayon")]
#[inline]
unsafe fn init_team_header(header: *mut u8, start: usize, max_i: usize, max_j: usize) {
	unsafe {
		header.cast::<AtomicUsize>().write(AtomicUsize::new(start));
		core::ptr::write_bytes(header.add(TEAM_COUNTER_BYTES), 0, max_i + max_j);
	}
}

/// The job counter and the LHS/RHS pack flags in an initialised [`gemm_team`] domain header.
///
/// # Safety
///
/// `header` must have been initialised by [`init_team_header`] with the same `max_i`, `max_j`,
/// and stay valid for `'a`.
#[cfg(feature = "rayon")]
#[inline]
unsafe fn team_header<'a>(header: *mut u8, max_i: usize, max_j: usize) -> (&'a AtomicUsize, &'a [AtomicU8], &'a [AtomicU8]) {
	unsafe {
		let gtid = &*header.cast::<AtomicUsize>();
		let flags = header.add(TEAM_COUNTER_BYTES).cast::<AtomicU8>();
		(
			gtid,
			core::slice::from_raw_parts(flags, max_i),
			core::slice::from_raw_parts(flags.add(max_i), max_j),
		)
	}
}

/// The strip claim mode: the production rule, or the `bench-internals` `GEMM_71_STRIPS` override
/// (`ForceOn` on the forced blocks, `ForceOff` on the later blocks of `first`).
#[cfg(feature = "rayon")]
#[derive(Copy, Clone, PartialEq, Eq)]
enum StripClaim {
	Default,
	ForceOn,
	ForceOff,
}

/// Whether a section claims whole column strips (`n_threads0` consecutive jobs, one strip of the
/// output) per counter increment instead of one job (#13, #71). At `depth <= 64` the old
/// small-depth rule (#13) applies to every orientation: a claim takes a whole strip when the
/// domain's job range spans at least two strips per member. Above depth 64 the claim applies only
/// to wide outputs (`wide`: `ncols >= 2 * nrows`, the tiling class of `milli_par_tiling`) whose
/// job range spans at least four strips per member, so that no member is left idle and tail
/// imbalance stays small; non-wide (square and tall) outputs stay on the per-job queue.
///
/// The `bench-internals` `GEMM_71_STRIPS` override forces the strip path on non-wide shapes too
/// (`all` at every depth block, `first` only on the first `Accum::Replace` block, later blocks
/// staying on the per-job queue) and uses the earlier two-strips-per-member threshold, for
/// reproducing the #71 measurements.
///
/// `PRIVATE_GEMM_X86_STRIP_CLAIM=0` in the environment (read once per process, see [`init`])
/// turns the strip claim off, so the same binary can be measured both ways.
#[cfg(feature = "rayon")]
#[inline]
fn claims_strips(
	depth: usize,
	n_threads0: usize,
	job_start: usize,
	job_end: usize,
	dom_width: usize,
	wide: bool,
	mode: StripClaim,
) -> bool {
	if n_threads0 <= 1 || job_start >= job_end || !strip_claim_enabled() || mode == StripClaim::ForceOff {
		return false;
	}
	let strips = (job_end - 1) / n_threads0 - job_start / n_threads0 + 1;
	if mode == StripClaim::ForceOn || depth <= 64 {
		strips >= 2 * dom_width
	} else {
		wide && strips >= 4 * dom_width
	}
}

unsafe impl Millikernel for Milli {
	unsafe fn call(
		&mut self,

		microkernel: unsafe extern "C" fn(),
		pack: unsafe extern "C" fn(),

		lhs: *const (),
		packed_lhs: *mut (),

		rhs: *const (),
		packed_rhs: *mut (),

		nrows: usize,
		ncols: usize,

		milli: &MillikernelInfo,
		pos: Position,
	) {
		unsafe {
			(if milli.micro.flags >> 63 == 1 {
				millikernel_rowmajor
			} else {
				millikernel_colmajor
			})(
				microkernel,
				pack,
				self.mr,
				self.nr,
				self.sizeof,
				lhs,
				packed_lhs,
				rhs,
				packed_rhs,
				nrows,
				ncols,
				milli,
				&mut { pos },
			)
		}
	}
}

#[derive(Copy, Clone)]
pub struct ForceSync<T>(pub T);
unsafe impl<T> Sync for ForceSync<T> {}
unsafe impl<T> Send for ForceSync<T> {}

#[cfg(feature = "rayon")]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct MilliParTiling {
	tall: bool,
	wide: bool,
	mf: usize,
	nf: usize,
}

#[cfg(feature = "rayon")]
// Keep the kernel operands, dimensions, strides, and workspace explicit.
#[allow(clippy::too_many_arguments)]
fn milli_par_tiling(
	nrows: usize,
	ncols: usize,
	depth: usize,
	mr: usize,
	nr: usize,
	sizeof: usize,
	n_threads: usize,
	l3_bytes: usize,
	ov: &GemmOverrides,
) -> MilliParTiling {
	let f = Ord::min(8, depth.div_ceil(64));
	let l3 = l3_bytes / sizeof / 64 / f;
	// `gemm_impl` caps each parallel block to `l3 / 16 * 16` rows, so compare against that
	// rounded-down block height (keeping `l3` directly only if `l3 < 16`).
	let l3_block = if l3 >= 16 { l3 / 16 * 16 } else { l3 };

	let tall = nrows >= 3 * ncols / 2 && nrows >= l3_block;
	let wide = ncols >= 2 * nrows;

	let mut mf = Ord::clamp(nrows.div_ceil(mr).div_ceil(2 * n_threads), 2, 4);
	if tall {
		mf = 16 / f;
	}
	if wide {
		mf = 2;
	}
	let mut nf = 32 / nr;
	if let Some(v) = ov.mf {
		mf = v;
	}
	if let Some(v) = ov.nf {
		nf = v;
	}
	LAST_USED.with(|c| {
		let mut u = c.get();
		u.mf = mf;
		u.nf = nf;
		c.set(u);
	});

	MilliParTiling { tall, wide, mf, nf }
}

#[cfg(feature = "rayon")]
unsafe impl Millikernel for MilliPar<'_> {
	unsafe fn call(
		&mut self,

		microkernel: unsafe extern "C" fn(),
		pack: unsafe extern "C" fn(),

		lhs: *const (),
		packed_lhs: *mut (),

		rhs: *const (),
		packed_rhs: *mut (),

		nrows: usize,
		ncols: usize,

		milli: &MillikernelInfo,
		pos: Position,
	) {
		let lhs = ForceSync(lhs);
		let mut rhs = ForceSync(rhs);
		let packed_lhs = ForceSync(packed_lhs);
		let packed_rhs = ForceSync(packed_rhs);
		let milli = ForceSync(milli);

		for slot in self.pack_tables.iter_mut() {
			*slot.get_mut() = 0;
		}

		let MilliParTiling { tall, wide, mf, nf } = milli_par_tiling(
			nrows,
			ncols,
			milli.0.micro.depth,
			self.mr,
			self.nr,
			self.sizeof,
			self.n_threads,
			CACHE_INFO[2].cache_bytes,
			&self.ov,
		);

		let n_threads0 = nrows.div_ceil(mf * self.mr);
		let n_threads1 = ncols.div_ceil(nf * self.nr);
		let n = n_threads0 * n_threads1;

		let mr = self.mr;
		let nr = self.nr;
		let hyper = self.hyper;
		let sizeof = self.sizeof;
		let n_threads = self.n_threads;
		let domains = self.domains;
		let pack_lhs_flag = self.pack_lhs;
		let pack_rhs_flag = self.pack_rhs;
		let max_i = self.max_i;
		let max_j = self.max_j;
		let table_stride = self.table_stride;
		let num_domains = self.num_domains();

		let fork = self.fork;
		let run_fork = |f: &(dyn Fn(usize) + Sync)| match fork {
			Some(fork) => fork.run(f),
			None => spindle::for_each_raw(n_threads, f),
		};

		let job_bounds = |start_p: usize, end_p: usize| -> (usize, usize) {
			let start = ((n as u128 * start_p as u128) / n_threads as u128) as usize;
			let end = ((n as u128 * end_p as u128) / n_threads as u128) as usize;
			(start, end)
		};

		if !rhs.0.is_null() && pack_rhs_flag {
			let depth = { milli }.0.micro.depth;

			if !wide {
				run_fork(&|j| {
					let (dom_idx, local_j, dom_width) = member_of(domains, n_threads, j);
					let (start_p, end_p, _, dom_packed_rhs) = domain_info(domains, n_threads, dom_idx, { packed_lhs }.0, { packed_rhs }.0);
					let (job_start, job_end) = job_bounds(start_p, end_p);
					if job_start == job_end {
						return;
					}
					let div = depth / dom_width;
					let rem = depth % dom_width;
					let start = local_j * div + local_j.min(rem);
					let end = start + div + usize::from(local_j < rem);
					if start == end {
						return;
					}
					let min_c = job_start / n_threads0;
					let max_c = (job_end - 1) / n_threads0;
					let col_blk_start = nf * min_c;
					let col_blk_end = (nf * (max_c + 1)).min(ncols.div_ceil(nr));
					let milli = { milli }.0;

					for i in col_blk_start..col_blk_end {
						let col = Ord::min(ncols, i * nr);
						let col_chunk = Ord::min(ncols - col, nr);

						let rhs = { rhs }.0.wrapping_byte_offset(milli.rhs_cs * i as isize);
						let dom_prhs = dom_packed_rhs.wrapping_byte_offset(milli.packed_rhs_cs * i as isize);

						// SAFETY: Participants within a domain write disjoint depth ranges `[start,
						// end)` of `dom_prhs`, and distinct domains own disjoint packing slabs.
						unsafe {
							pack_rhs(
								dom_prhs.wrapping_byte_offset((start * col_chunk * sizeof) as isize),
								rhs.wrapping_byte_offset(start as isize * milli.micro.rhs_rs),
								end - start,
								col_chunk,
								milli.micro.rhs_rs,
								milli.micro.rhs_cs,
								sizeof,
							);
						}
					}
				});
				rhs.0 = null();
			}
		}

		let depth = { milli }.0.micro.depth;
		#[cfg(feature = "bench-internals")]
		let strip_claim = self.strip_claim;
		#[cfg(not(feature = "bench-internals"))]
		let strip_claim = StripClaim::Default;
		// The claim granularity of each domain's counter: whole column strips for every orientation
		// at depth <= 64 with at least two strips per member, and for wide outputs above depth 64
		// with at least four strips per member (#13, #71); single jobs otherwise. The counter
		// holds a strip index or a job index.
		let domain_claims_strips = |dom_idx: usize, dom_width: usize| -> (bool, usize, usize) {
			let (start_p, end_p, _, _) = domain_info(domains, n_threads, dom_idx, { packed_lhs }.0, { packed_rhs }.0);
			let (job_start, job_end) = job_bounds(start_p, end_p);
			(
				claims_strips(depth, n_threads0, job_start, job_end, dom_width, wide, strip_claim),
				job_start,
				job_end,
			)
		};
		let counter_start = |strips: bool, job_start: usize| if strips { job_start / n_threads0 } else { job_start };

		// `gemm_team`: each domain's counter and pack flags live in the domain's own storage
		// header. Up to `MAX_SELF_INIT_DOMAINS` domains, the first member of a domain to arrive
		// in the compute section writes that header (so its page is first touched on the
		// domain's own node and the caller never writes it); above that, the caller does.
		let team = domains.is_some_and(|d| !d.slabs[0].header.is_null());
		let header_ready: [AtomicU8; MAX_SELF_INIT_DOMAINS] = [const { AtomicU8::new(0) }; MAX_SELF_INIT_DOMAINS];
		let self_init = team && num_domains <= MAX_SELF_INIT_DOMAINS;
		if team && !self_init {
			let plan = domains.unwrap();
			for (dom_idx, slab) in plan.slabs.iter().enumerate() {
				let dom_width = slab.end - slab.start;
				let (strips, job_start, _) = domain_claims_strips(dom_idx, dom_width);
				// SAFETY: `slab.header` is this domain's 64-byte-aligned header, sized by
				// `gemm_team_scratch` for `TEAM_COUNTER_BYTES + max_i + max_j` bytes, and no
				// participant is running.
				unsafe { init_team_header(slab.header, counter_start(strips, job_start), max_i, max_j) };
			}
		}

		let mut stack_gtids: [CachePaddedAtomicUsize; MAX_STACK_DOMAINS] =
			core::array::from_fn(|_| CachePaddedAtomicUsize(AtomicUsize::new(0)));
		let gtids: &mut [CachePaddedAtomicUsize] = if team {
			&mut stack_gtids[..0]
		} else if num_domains <= MAX_STACK_DOMAINS {
			&mut stack_gtids[..num_domains]
		} else {
			self.extra_gtids.as_deref_mut().expect("extra_gtids required when domains > MAX_STACK_DOMAINS")
		};
		for (dom_idx, counter) in gtids.iter_mut().enumerate() {
			let (start_p, end_p, _, _) = domain_info(domains, n_threads, dom_idx, { packed_lhs }.0, { packed_rhs }.0);
			let (strips, job_start, _) = domain_claims_strips(dom_idx, end_p - start_p);
			*counter.0.get_mut() = counter_start(strips, job_start);
		}
		let gtids: &[CachePaddedAtomicUsize] = &*gtids;
		let pack_tables: &[AtomicU8] = &*self.pack_tables;

		run_fork(&|j| {
			let (dom_idx, _, dom_width) = member_of(domains, n_threads, j);
			let (_, _, dom_packed_lhs, dom_packed_rhs) = domain_info(domains, n_threads, dom_idx, { packed_lhs }.0, { packed_rhs }.0);
			let (strips, job_start, job_end) = domain_claims_strips(dom_idx, dom_width);
			if job_start >= job_end {
				return;
			}
			let (gtid, pack_lhs_job, pack_rhs_job) = if team {
				let header = domains.unwrap().slabs[dom_idx].header;
				if self_init {
					let ready = &header_ready[dom_idx];
					if ready.load(Ordering::Acquire) != 2 {
						if ready.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire).is_ok() {
							// SAFETY: this member won the domain's initialisation claim, so no
							// other member reads the header until `ready` is 2; the header is
							// sized and aligned as `init_team_header` requires.
							unsafe { init_team_header(header, counter_start(strips, job_start), max_i, max_j) };
							ready.store(2, Ordering::Release);
						} else {
							// The initialising member never waits while it holds the claim, so a
							// fork that runs its participants one after another never gets here.
							while ready.load(Ordering::Acquire) != 2 {
								core::hint::spin_loop();
							}
						}
					}
				}
				// SAFETY: the header was initialised above (or by the caller before `run_fork`)
				// with the same `max_i`, `max_j`, and lives for the whole call.
				unsafe { team_header(header, max_i, max_j) }
			} else {
				let (l, r) = domain_tables(pack_tables, table_stride, max_i, max_j, dom_idx);
				(&gtids[dom_idx].0, l, r)
			};
			let plhs = if pack_lhs_flag { dom_packed_lhs } else { { lhs }.0 as *mut () };
			let prhs = if pack_rhs_flag { dom_packed_rhs } else { { rhs }.0 as *mut () };

			let run_job = |tid: usize| {
				let milli = { milli }.0;

				// SAFETY: Every `tid` in `0..n` is claimed at most once across all domains and maps
				// to a disjoint destination tile; packing into `plhs` / `prhs` is coordinated
				// within this domain by `pack_lhs_job` / `pack_rhs_job`, and distinct domains own
				// disjoint slabs.
				unsafe {
					millikernel_par(
						tid,
						n,
						// unread by `millikernel_par`; kept for its (unchanged) signature
						&[],
						pack_lhs_job,
						pack_rhs_job,
						&AtomicUsize::new(0),
						hyper,
						mr,
						nr,
						sizeof,
						mf,
						nf,
						microkernel,
						pack,
						{ lhs }.0,
						plhs,
						{ rhs }.0,
						prhs,
						nrows,
						ncols,
						milli,
						pos,
						tall,
					);
				}
			};

			if strips {
				#[cfg(feature = "bench-internals")]
				STRIP_CLAIM_USES.fetch_add(1, Ordering::SeqCst);
				// One claim takes the domain's part of one column strip: `n_threads0` row-adjacent
				// jobs run back to back on this member instead of being dealt to concurrent ones.
				loop {
					let strip = gtid.fetch_add(1, Ordering::Relaxed);
					let lo = Ord::max(job_start, strip.saturating_mul(n_threads0));
					if lo >= job_end {
						return;
					}
					let hi = Ord::min(job_end, (strip + 1) * n_threads0);
					for tid in lo..hi {
						run_job(tid);
					}
				}
			} else {
				loop {
					let tid = gtid.fetch_add(1, Ordering::Relaxed);
					if tid >= job_end {
						return;
					}
					run_job(tid);
				}
			}
		});
	}
}

#[inline(never)]
// Keep the kernel operands, dimensions, strides, and workspace explicit.
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_imp(
	millikernel: &mut dyn Millikernel,

	microkernel: &[unsafe extern "C" fn()],
	pack: &[unsafe extern "C" fn()],

	mr: usize,
	nr: usize,

	lhs: *const (),
	packed_lhs: *mut (),

	rhs: *const (),
	packed_rhs: *mut (),

	nrows: usize,
	ncols: usize,

	row_chunk: &[usize],
	col_chunk: &[usize],
	lhs_rs: &[isize],
	rhs_cs: &[isize],
	packed_lhs_rs: &[isize],
	packed_rhs_cs: &[isize],

	row: usize,
	col: usize,

	pos: Position,
	info: &MicrokernelInfo,
) {
	let _ = mr;

	type StackEntry = (
		*const (),
		*mut (),
		*const (),
		*mut (),
		usize,
		usize,
		usize,
		usize,
		usize,
		usize,
		usize,
		usize,
		bool,
		bool,
		bool,
		bool,
	);
	let mut stack: [StackEntry; 16] = const { [(null(), null_mut(), null(), null_mut(), 0, 0, 0, 0, 0, 0, 0, 0, false, false, false, false); 16] };

	stack[0] = (
		lhs, packed_lhs, rhs, packed_rhs, row, col, nrows, ncols, 0, 0, 0, 0, false, false, false, false,
	);

	let mut pos = pos;
	let mut depth = 0;
	let max_depth = row_chunk.len();

	let milli_rs = *lhs_rs.last().unwrap();
	let milli_cs = *rhs_cs.last().unwrap();

	let micro_rs = info.lhs_rs;
	let micro_cs = info.rhs_cs;

	let milli = MillikernelInfo {
		lhs_rs: milli_rs,
		packed_lhs_rs: *packed_lhs_rs.last().unwrap(),
		rhs_cs: milli_cs,
		packed_rhs_cs: *packed_rhs_cs.last().unwrap(),
		micro: *info,
	};
	let microkernel = microkernel[nr - 1];
	let pack = pack[0];

	let q = row_chunk.len();
	let row_chunk = &row_chunk[..q - 1];
	let col_chunk = &col_chunk[..q - 1];
	let lhs_rs = &lhs_rs[..q];
	let packed_lhs_rs = &packed_lhs_rs[..q];
	let rhs_cs = &rhs_cs[..q];
	let packed_rhs_cs = &packed_rhs_cs[..q];
	let force_pack_lhs = milli.micro.flags & FLAGS_PACK_A_FORCE != 0;

	loop {
		let (lhs, packed_lhs, rhs, packed_rhs, row, col, nrows, ncols, i, j, ii, jj, is_packed_lhs, is_packed_rhs, row_rev, col_rev) = stack[depth];
		let row_rev = false;
		let col_rev = false;

		if depth + 1 == max_depth {
			let mut lhs = lhs;
			let mut rhs = rhs;

			pos.row = row;
			pos.col = col;

			if is_packed_lhs && lhs != packed_lhs && !force_pack_lhs {
				lhs = null();
			}
			if is_packed_rhs && rhs != packed_rhs {
				rhs = null();
			}

			unsafe {
				millikernel.call(microkernel, pack, lhs, packed_lhs, rhs, packed_rhs, nrows, ncols, &milli, pos);
			}

			while depth > 0 {
				depth -= 1;

				let (_, _, _, _, _, _, nrows, ncols, i, j, ii, jj, _, _, _, _) = &mut stack[depth];

				let col_chunk = col_chunk[depth];
				let row_chunk = row_chunk[depth];

				let j_chunk = Ord::min(col_chunk, *ncols - *j);
				let i_chunk = Ord::min(row_chunk, *nrows - *i);

				if milli.micro.flags & FLAGS_ROWMAJOR == 0 {
					*i += i_chunk;
					*ii += 1;
					if *i == *nrows {
						*i = 0;
						*ii = 0;
						*j += j_chunk;
						*jj += 1;

						if *j == *ncols {
							if depth == 0 {
								return;
							}

							*j = 0;
							*jj = 0;
							continue;
						}
					}
				} else {
					*j += j_chunk;
					*jj += 1;
					if *j == *ncols {
						*j = 0;
						*jj = 0;
						*i += i_chunk;
						*ii += 1;

						if *i == *nrows {
							*i = 0;
							*ii = 0;
							if depth == 0 {
								return;
							}
							continue;
						}
					}
				}
				break;
			}
		} else {
			let col_chunk = col_chunk[depth];
			let row_chunk = row_chunk[depth];
			let rhs_cs = rhs_cs[depth];
			let lhs_rs = lhs_rs[depth];
			let prhs_cs = packed_rhs_cs[depth];
			let plhs_rs = packed_lhs_rs[depth];

			let last_row_chunk = if nrows == 0 { 0 } else { ((nrows - 1) % row_chunk) + 1 };

			let last_col_chunk = if ncols == 0 { 0 } else { ((ncols - 1) % col_chunk) + 1 };

			let (i, ii) = if row_rev {
				(nrows - last_row_chunk - i, nrows.div_ceil(row_chunk) - 1 - ii)
			} else {
				(i, ii)
			};

			let (j, jj) = if col_rev {
				(ncols - last_col_chunk - j, ncols.div_ceil(col_chunk) - 1 - jj)
			} else {
				(j, jj)
			};
			assert!(i as isize >= 0);
			assert!(j as isize >= 0);

			let j_chunk = Ord::min(col_chunk, ncols - j);
			let i_chunk = Ord::min(row_chunk, nrows - i);

			depth += 1;
			stack[depth] = (
				lhs.wrapping_byte_offset(lhs_rs * ii as isize),
				packed_lhs.wrapping_byte_offset(plhs_rs * ii as isize),
				rhs.wrapping_byte_offset(rhs_cs * jj as isize),
				packed_rhs.wrapping_byte_offset(prhs_cs * jj as isize),
				row + i,
				col + j,
				i_chunk,
				j_chunk,
				0,
				0,
				0,
				0,
				is_packed_lhs || (j > 0 && packed_lhs_rs[depth - 1] != 0),
				is_packed_rhs || (i > 0 && packed_rhs_cs[depth - 1] != 0),
				jj % 2 == 1,
				ii % 2 == 1,
			);
			continue;
		}
	}
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum InstrSet {
	Avx256,
	Avx512,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DType {
	F32,
	F64,
	C32,
	C64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Accum {
	/// Overwrite the destination: `dst = alpha * lhs * rhs`. With `depth == 0` the contraction is
	/// empty, so the stored entries become the zeros of `dst`.
	Replace,
	/// Add into an initialized destination: `dst += alpha * lhs * rhs`. With `depth == 0` this
	/// leaves `dst` unchanged.
	Add,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IType {
	U32,
	U64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DstKind {
	Lower,
	Upper,
	Full,
}

/// An executor the parallel stages of [`gemm_with`] run on.
///
/// The kernel decomposes its own work (shared packing, a dynamic job queue) and only needs
/// "run `f(j)` on `width` participants and wait". A [`Fork`] supplies those participants, so a
/// caller that owns a fixed set of threads (a thread team, a pool of its own) can keep the
/// kernel on them instead of on spindle's global pool.
///
/// # Contract
///
/// [`run`](Fork::run) calls `f(j)` exactly once for each `j` in `0..self.width()`, possibly
/// concurrently, and returns only after every call has finished. The kernel calls `run` several
/// times per product from one calling thread, never re-entrantly (a [`Fork`] need not be `Sync`:
/// it is only ever used by the thread that called [`gemm_with`], and `f` never touches it), and
/// expects the participants to see its writes made before `run` (and the caller to see theirs
/// after it), as a fork-join barrier provides. A width of 0 or 1 is run inline by the kernel
/// without calling `run`.
///
/// No call of `f` waits for another one, so a [`Fork`] may run the participants one after another
/// on a single thread; it only has to be a correct fork-join, not a concurrent one.
pub trait Fork {
	/// Number of participants `run` provides.
	fn width(&self) -> usize;

	/// Call `f(j)` once for every `j` in `0..self.width()` and return when all have finished.
	fn run(&self, f: &(dyn Fn(usize) + Sync));
}

/// Job tables of the parallel stages, borrowed from caller memory, for
/// [`gemm_with_scratch`] and [`gemm_with_packing`].
///
/// The kernel resets every entry at the start of each call, so the same bytes can be reused
/// for any shape (the tables are only as long as the current product needs). Supply them from
/// a workspace that is already paid for instead of letting each call allocate them.
pub struct MilliScratch<'a> {
	tables: &'a mut [core::mem::MaybeUninit<u8>],
}

impl<'a> MilliScratch<'a> {
	/// Bytes [`new`](MilliScratch::new) or [`from_uninit`](MilliScratch::from_uninit) needs for
	/// a single-domain product of at most `nrows x ncols`: one byte per row block and one per
	/// column block, i.e. `nrows + ncols` in the worst case (`mr = nr = 1`).
	pub const fn required(nrows: usize, ncols: usize) -> usize {
		nrows.saturating_add(ncols)
	}

	/// Bytes [`new`](MilliScratch::new) or [`from_uninit`](MilliScratch::from_uninit) needs for
	/// a product of at most `nrows x ncols` partitioned across `domains` L3 domains in
	/// [`gemm_with_packing`].
	///
	/// For `domains <= 1`, this equals [`required`](MilliScratch::required). For `domains > 1`,
	/// each domain's job tables are separated onto distinct 64-byte cache lines so domains do not
	/// false-share claim flags, and when `domains > 64` space for per-domain atomic job counters
	/// is included as well.
	pub const fn required_for_domains(nrows: usize, ncols: usize, domains: usize) -> usize {
		let per_domain = Self::required(nrows, ncols);
		if domains <= 1 {
			return per_domain;
		}
		let stride = per_domain.div_ceil(CACHE_LINE_BYTES).saturating_mul(CACHE_LINE_BYTES);
		let tables = (CACHE_LINE_BYTES - 1).saturating_add(domains.saturating_mul(stride));
		if domains > MAX_STACK_DOMAINS {
			tables.saturating_add(domains.saturating_mul(CACHE_LINE_BYTES))
		} else {
			tables
		}
	}

	/// Borrow `mem` as the job tables. A shorter buffer is not an error: a call whose product
	/// needs more than `mem.len()` bytes falls back to allocating them.
	pub fn new(mem: &'a mut [u8]) -> MilliScratch<'a> {
		// SAFETY: `MaybeUninit<u8>` has the same layout as `u8`, and the kernel only writes
		// initialised bytes into `tables`, so `mem` remains fully initialised on drop.
		MilliScratch {
			tables: unsafe { core::slice::from_raw_parts_mut(mem.as_mut_ptr().cast(), mem.len()) },
		}
	}

	/// Borrow uninitialised `mem` as the job tables without requiring the caller to zero-fill it.
	///
	/// The kernel initialises only the prefix each call actually uses. A shorter buffer falls
	/// back to allocating the job tables, as with [`new`](MilliScratch::new).
	pub fn from_uninit(mem: &'a mut [core::mem::MaybeUninit<u8>]) -> MilliScratch<'a> {
		MilliScratch { tables: mem }
	}
}

/// One L3 cache domain's participant range and caller-owned packing storage, for
/// [`gemm_with_packing`].
///
/// The slice of `PackDomain`s passed to [`gemm_with_packing`] must contiguously partition
/// `0..fork.width().max(1)` in ascending order: each range must be non-empty, the first must
/// start at `0`, each subsequent range must start where the previous one ended, and the last
/// must end at `fork.width().max(1)`.
///
/// Each domain's `storage` must hold at least
/// [`gemm_packing_bytes`]`(dtype, instr, nrows, ncols, depth)` bytes. The kernel neither
/// allocates nor zero-fills `storage`; every byte a domain relies on is written by that domain's
/// participants, and no participant reads or writes another domain's storage.
pub struct PackDomain<'a> {
	/// Contiguous, non-empty range of [`Fork`] participant indices belonging to this L3 domain.
	pub participants: core::ops::Range<usize>,
	/// Caller-owned uninitialised packing storage shared by `participants`.
	pub storage: &'a mut [core::mem::MaybeUninit<u8>],
}

/// One participant's L3-domain placement, for [`gemm_team`] (NUMA workspace v1 spec D6; the same
/// shape as `t4a-gemm`'s `DomainSlot`).
///
/// Passed as `&[DomainSlot]` of length `fork.width()`, indexed by participant. Participants of
/// one domain need not have adjacent indices (for example under a `Spread` placement).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DomainSlot {
	/// Index into the caller's per-domain storage list (`0..per_domain.len()`).
	pub domain: usize,
	/// This participant's rank within its domain (`0..width`), distinct across the domain.
	pub rank: usize,
	/// Number of participants in this domain (`>= 1`), the same for every member.
	pub width: usize,
}

/// Caller storage that [`gemm_team`] needs, in bytes, as returned by [`gemm_team_scratch`]
/// (the same shape as `t4a-gemm`'s `TeamScratch`, counted in bytes because this crate takes
/// `&mut [MaybeUninit<u8>]` storage):
/// - `per_domain`: one uninitialised buffer per L3 domain, holding the domain's shared packed LHS
///   and RHS slabs plus the domain's job counter and pack flags (D4/D7);
/// - `per_member`: one buffer per participant. Always `0` here: this kernel shares both packed
///   operands inside a domain, so [`gemm_team`] takes no per-member storage.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TeamScratch {
	pub per_domain: usize,
	pub per_member: usize,
}

impl TeamScratch {
	/// No storage.
	pub const EMPTY: Self = Self {
		per_domain: 0,
		per_member: 0,
	};

	/// A requirement large enough for either `self` or `other`.
	#[inline]
	pub fn or(self, other: Self) -> Self {
		Self {
			per_domain: self.per_domain.max(other.per_domain),
			per_member: self.per_member.max(other.per_member),
		}
	}
}

/// The storage of a product's L3 domains, as handed to the internal driver.
enum Domains<'a, 'b> {
	/// [`gemm_with_packing`]: contiguous participant ranges; job tables in [`MilliScratch`].
	Ranges(&'a mut [PackDomain<'b>]),
	/// [`gemm_team`]: a per-participant map; job tables inside each domain's storage.
	Team {
		slots: &'a [DomainSlot],
		storage: &'a mut [&'b mut [core::mem::MaybeUninit<u8>]],
	},
}

// The lower update's scratch: per thread, grown on the first call of a shape
// and reused from then on, so a steady-state call allocates nothing
// (tensor4all/faer#111). Sized by the caller from the packer's padded extent.
thread_local! {
	static SYRK_MEM: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// The current thread's lower-update scratch as `(capacity, data pointer)`: a
/// repeated call must leave both unchanged, i.e. reuse the allocation.
#[cfg(test)]
fn syrk_scratch_probe() -> (usize, *const f64) {
	SYRK_MEM.with(|mem| {
		let mem = mem.borrow();
		(mem.capacity(), mem.as_ptr())
	})
}

/// Lower-triangular rank-`k` update `C += alpha * L L^T` for one row block of
/// `C`, the trailing update of a blocked Cholesky factorization, through the
/// packed 8x6 AVX2 kernel.
///
/// * `l` is `n x k`, column-major, row stride 1.
/// * `c` is `n x n`, column-major, row stride 1; only rows `[i0, i0 + rows)` and the entries at or
///   below the diagonal are read or written.
/// * `beta` is [`Accum::Add`] to add into `C` (whose block must be initialized) or
///   [`Accum::Replace`] to overwrite it.
///
/// The blocks are independent, and each entry's sum over the depth is the same
/// one a whole-range call makes, so a caller may hand different rows to
/// different threads and reach bit-identical results.
///
/// Returns `false` without touching anything when this CPU or shape is outside
/// the packed driver (a CPU the GEMM gate does not admit, `k == 0`, a depth
/// above the driver's one-panel limit, a zero stride, or a block outside `C`);
/// the caller keeps its own product in that case. The scratch is per thread:
/// `ceil(rows / 8) * 8 * k` plus `6 * k` `f64` elements (the packer writes whole
/// 8-row tiles), grown on demand and reused, so a steady-state call allocates
/// nothing.
///
/// # Safety
///
/// * `l` must be valid for reads of `n x k` column-major `f64` with row stride 1 and leading
///   dimension `lda`: `l.add((n - 1) + (k - 1) * lda)` must be in bounds when `n, k > 0`.
/// * `c` must be valid for writes, and for reads when `beta` is [`Accum::Add`], of `n x n`
///   column-major `f64` with row stride 1 and leading dimension `ldc`.
/// * The `l` and `c` regions must not overlap, and the caller must have exclusive access to the
///   rows `[i0, i0 + rows)` of `c` for the duration of the call. Sharing `c` between threads is
///   sound only when each thread holds a different row block; `l` may be shared between them.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn syrk_lower_block(
	n: usize,
	k: usize,
	l: *const f64,
	lda: usize,
	c: *mut f64,
	ldc: usize,
	alpha: f64,
	beta: Accum,
	i0: usize,
	rows: usize,
) -> bool {
	// Reject every unsupported shape before touching the workspace: a rejected
	// call must not overflow the size arithmetic or grow a buffer.
	if !packed_avx2::haswell()
		|| k == 0
		|| k > packed_avx2::SYRK_DEPTH_PANEL
		|| lda == 0
		|| ldc == 0
		|| rows == 0
		|| i0 > n
		|| rows > n - i0
	{
		return false;
	}
	let pa_len = packed_avx2::lhs_pack_len(rows, k);
	// `k <= SYRK_DEPTH_PANEL` above, so only the product can overflow.
	let Some(total) = pa_len.checked_add(6 * k) else {
		return false;
	};
	SYRK_MEM.with(|mem| {
		let mut mem = mem.borrow_mut();
		if mem.len() < total {
			mem.resize(total, 0.);
		}
		let (pa, pb) = mem.split_at_mut(pa_len);
		packed_avx2::syrk_lower_block(n, k, l, lda, c, ldc, alpha, beta, i0, rows, pa.as_mut_ptr(), pb.as_mut_ptr())
	})
}

/// Like [`gemm_with_scratch`], but the packed operand slabs are supplied by the caller in
/// `domains` (one shared slab per L3 cache domain) instead of coming from the calling thread's
/// `thread_local! MEM`.
///
/// The kernel neither allocates nor zero-fills any domain's packing storage: every byte a domain
/// reads from its slab is first written by that domain's participants, and no participant reads
/// or writes another domain's slab. When `scratch` holds at least
/// [`MilliScratch::required_for_domains`]`(nrows, ncols, domains.len())` bytes (and
/// `domains.len() <= 64`), the call performs zero heap allocations from the very first call,
/// without touching any thread-local packing memory.
///
/// With a single domain (`0..fork.width().max(1)`), the blocking, packing layout, and arithmetic
/// match [`gemm_with_scratch`] bit for bit. When `fork.width() <= 1`, the product runs inline on
/// the calling thread using `domains[0].storage` without calling [`Fork::run`].
///
/// # Safety
///
/// The same as [`gemm_with`].
///
/// # Panics
///
/// Before writing to `dst`, if:
/// * `domains` does not contiguously partition `0..fork.width().max(1)` into non-empty ascending
///   ranges; or
/// * any domain's `storage` is shorter than [`gemm_packing_bytes`]`(dtype, instr, nrows, ncols,
///   depth)`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_with_packing(
	dtype: DType,
	itype: IType,

	instr: InstrSet,
	nrows: usize,
	ncols: usize,
	depth: usize,

	dst: *mut (),
	dst_rs: isize,
	dst_cs: isize,
	dst_row_idx: *const (),
	dst_col_idx: *const (),
	dst_kind: DstKind,

	beta: Accum,

	lhs: *const (),
	lhs_rs: isize,
	lhs_cs: isize,
	conj_lhs: bool,

	real_diag: *const (),
	diag_stride: isize,

	rhs: *const (),
	rhs_rs: isize,
	rhs_cs: isize,
	conj_rhs: bool,

	alpha: *const (),

	fork: &dyn Fork,
	scratch: MilliScratch<'_>,
	domains: &mut [PackDomain<'_>],
) {
	let width = fork.width().max(1);
	let ov = overrides();
	let required = gemm_packing_bound_with(dtype, instr, nrows, ncols, depth, &ov);
	assert!(!domains.is_empty(), "gemm_with_packing: domains must not be empty");
	let mut expected_start = 0usize;
	for dom in domains.iter() {
		assert!(!dom.participants.is_empty(), "gemm_with_packing: domain participant range must not be empty");
		assert_eq!(
			dom.participants.start, expected_start,
			"gemm_with_packing: domain participant ranges must contiguously partition 0..width"
		);
		assert!(
			dom.storage.len() >= required,
			"gemm_with_packing: domain storage is shorter than gemm_packing_bytes"
		);
		expected_start = dom.participants.end;
	}
	assert_eq!(
		expected_start, width,
		"gemm_with_packing: domain participant ranges must cover 0..width"
	);

	// SAFETY: Caller upholds the `gemm_with` safety contract, and `domains` has been validated
	// to partition `0..width` with at least `gemm_packing_bytes` bytes per domain.
	unsafe {
		gemm_impl(
			ov,
			dtype,
			itype,
			instr,
			nrows,
			ncols,
			depth,
			dst,
			dst_rs,
			dst_cs,
			dst_row_idx,
			dst_col_idx,
			dst_kind,
			beta,
			lhs,
			lhs_rs,
			lhs_cs,
			conj_lhs,
			real_diag,
			diag_stride,
			rhs,
			rhs_rs,
			rhs_cs,
			conj_rhs,
			alpha,
			width,
			Some(fork),
			Some(scratch),
			None,
			Some(Domains::Ranges(domains)),
		)
	}
}

/// Caller storage for [`gemm_team`] on a `nrows x ncols` product of depth `depth` of `dtype`
/// with `instr` (t4a-private-gemm-x86#37, NUMA workspace v1 spec §5; the same query shape as
/// `t4a-gemm`'s `gemm_team_scratch`).
///
/// `per_domain` is the bytes each domain's storage must hold: the shared packed LHS and RHS
/// slabs of [`gemm_packing_bytes`] (both orientations, parallel and inline, with page-alignment
/// padding) plus the domain's job counter and pack flags (`64 + nrows + ncols` bytes) and 63
/// bytes of cache-line alignment padding, so any `&mut [MaybeUninit<u8>]` of this length
/// suffices. Small shapes ask only for what their blocking packs; large shapes keep the
/// L3-bounded blocking of [`gemm_with`]. `per_member` is always `0`.
///
/// `max_domain_width` does not change the result for this kernel (each domain's flags are
/// sized by the shape, not by its width); it is taken so that callers can use one query
/// signature for every team-driven backend. Returns [`TeamScratch::EMPTY`] when
/// `nrows == 0 || ncols == 0 || depth == 0`.
pub fn gemm_team_scratch(dtype: DType, instr: InstrSet, nrows: usize, ncols: usize, depth: usize, max_domain_width: usize) -> TeamScratch {
	gemm_team_scratch_with(dtype, instr, nrows, ncols, depth, max_domain_width, &overrides())
}

fn gemm_team_scratch_with(
	dtype: DType,
	instr: InstrSet,
	nrows: usize,
	ncols: usize,
	depth: usize,
	max_domain_width: usize,
	ov: &GemmOverrides,
) -> TeamScratch {
	let _ = max_domain_width;
	let packing = gemm_packing_bound_with(dtype, instr, nrows, ncols, depth, ov);
	if packing == 0 {
		return TeamScratch::EMPTY;
	}
	TeamScratch {
		per_domain: (CACHE_LINE_BYTES - 1)
			.saturating_add(TEAM_COUNTER_BYTES)
			.saturating_add(nrows.saturating_add(ncols))
			.saturating_add(packing),
		per_member: 0,
	}
}

/// An upper bound on [`gemm_team_scratch`] over every product of at most
/// `nrows x ncols x depth`, non-decreasing in each argument: `per_domain` is the domain header
/// of the largest shape plus [`gemm_packing_bound`], and `per_member` is `0`. A caller that
/// sizes each domain's storage once for many products (t4a-private-gemm-x86#37) can use it in
/// place of [`gemm_team_scratch`]. It is the same query as [`gemm_team_scratch`].
/// `max_domain_width` does not change the result. Returns [`TeamScratch::EMPTY`] when any of
/// `nrows`, `ncols`, `depth` is `0`.
pub fn gemm_team_scratch_bound(dtype: DType, instr: InstrSet, nrows: usize, ncols: usize, depth: usize, max_domain_width: usize) -> TeamScratch {
	gemm_team_scratch(dtype, instr, nrows, ncols, depth, max_domain_width)
}

/// Team-driven parallel GEMM on caller storage (t4a-private-gemm-x86#37, #12, #13; NUMA
/// workspace v1 spec §5): like [`gemm_with_packing`], but the L3 domains reach the kernel as a
/// per-participant map (`domains[p]` for participant `p`, D6) rather than contiguous ranges, and
/// every piece of per-domain state lives in that domain's own storage `per_domain[d]` (D7).
///
/// - **Storage.** Each `per_domain[d]` holds domain `d`'s shared packed LHS and RHS slabs and its
///   job counter and pack flags. The kernel neither allocates nor zero-fills it, and the calling
///   thread never writes it (up to 256 domains; above that the caller writes each domain's counter
///   and flags, never its slabs): every byte of `per_domain[d]` is first written by a participant
///   of domain `d`. When every domain is cut inside one NUMA node, each domain's memory is
///   therefore first-touched and read on that node, whatever order the [`Fork`] starts its
///   participants in and however they are spread over the participant indices (#12).
/// - **Work split.** The output jobs are split over the domains in proportion to their width, in
///   order of domain index; inside a domain, members claim jobs from the domain's own counter and
///   pack the domain's slabs cooperatively, as in [`gemm_with_scratch`]. At depth <= 64 a claim
///   takes a whole strip instead of one tile when the domain's job range has at least two output
///   column strips per member (#13); above depth 64 this applies only to wide outputs
///   (`ncols >= 2 * nrows`) with at least four strips per member (#71).
/// - **Allocation.** With `per_domain.len() <= 64`, a call performs no heap allocation and no
///   thread-local packing memory is touched, from the very first call.
/// - **Results.** The blocking, packing layout, and per-tile arithmetic are those of
///   [`gemm_with_scratch`], so the output is bit-for-bit the same for any domain map.
///
/// When `fork.width() <= 1`, the product runs inline on the calling thread in
/// `per_domain[domains[0].domain]` without calling [`Fork::run`].
///
/// # Safety
///
/// The same as [`gemm_with`], plus: the ranks of the members of one domain must be distinct
/// (checked only with debug assertions).
///
/// # Panics
///
/// Before writing to `dst`, if:
/// * `domains.len() != fork.width().max(1)` or `per_domain` is empty;
/// * a slot names a domain outside `per_domain`, has `width == 0` or `rank >= width`, or a domain's
///   member count differs from the `width` its members give;
/// * any `per_domain[d]` is shorter than [`gemm_team_scratch`]`(dtype, instr, nrows, ncols, depth,
///   _).per_domain`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_team(
	dtype: DType,
	itype: IType,

	instr: InstrSet,
	nrows: usize,
	ncols: usize,
	depth: usize,

	dst: *mut (),
	dst_rs: isize,
	dst_cs: isize,
	dst_row_idx: *const (),
	dst_col_idx: *const (),
	dst_kind: DstKind,

	beta: Accum,

	lhs: *const (),
	lhs_rs: isize,
	lhs_cs: isize,
	conj_lhs: bool,

	real_diag: *const (),
	diag_stride: isize,

	rhs: *const (),
	rhs_rs: isize,
	rhs_cs: isize,
	conj_rhs: bool,

	alpha: *const (),

	fork: &dyn Fork,
	domains: &[DomainSlot],
	per_domain: &mut [&mut [core::mem::MaybeUninit<u8>]],
) {
	let width = fork.width().max(1);
	assert_eq!(domains.len(), width, "gemm_team: domains.len() must equal fork.width().max(1)");
	assert!(!per_domain.is_empty(), "gemm_team: per_domain must not be empty");
	for (p, slot) in domains.iter().enumerate() {
		assert!(
			slot.domain < per_domain.len(),
			"gemm_team: participant {p} names domain {} outside per_domain ({} domains)",
			slot.domain,
			per_domain.len()
		);
		assert!(
			slot.width > 0 && slot.rank < slot.width,
			"gemm_team: participant {p} has rank {} / width {}",
			slot.rank,
			slot.width
		);
	}
	let ov = overrides();
	let required = gemm_team_scratch_with(dtype, instr, nrows, ncols, depth, 0, &ov).per_domain;
	for dom in per_domain.iter() {
		assert!(
			dom.len() >= required,
			"gemm_team: domain storage is shorter than gemm_team_scratch(..).per_domain"
		);
	}

	// Zero depth: `gemm_team_scratch` asks for no storage and the product packs nothing, so it
	// runs inline on the calling thread with no packing pages (writing `Replace` as
	// `gemm_with_scratch` does at depth 0), without carving a domain header out of the storage.
	if depth == 0 {
		// SAFETY: Caller upholds the `gemm_with` safety contract; the empty stack holds the zero
		// packing pages a zero-depth product needs.
		unsafe {
			gemm_impl(
				ov,
				dtype,
				itype,
				instr,
				nrows,
				ncols,
				depth,
				dst,
				dst_rs,
				dst_cs,
				dst_row_idx,
				dst_col_idx,
				dst_kind,
				beta,
				lhs,
				lhs_rs,
				lhs_cs,
				conj_lhs,
				real_diag,
				diag_stride,
				rhs,
				rhs_rs,
				rhs_cs,
				conj_rhs,
				alpha,
				1,
				None,
				None,
				Some(&mut []),
				None,
			)
		}
		return;
	}

	// SAFETY: Caller upholds the `gemm_with` safety contract and distinct ranks; `domains` and
	// `per_domain` have been checked above (member counts are checked before any write).
	unsafe {
		gemm_impl(
			ov,
			dtype,
			itype,
			instr,
			nrows,
			ncols,
			depth,
			dst,
			dst_rs,
			dst_cs,
			dst_row_idx,
			dst_col_idx,
			dst_kind,
			beta,
			lhs,
			lhs_rs,
			lhs_cs,
			conj_lhs,
			real_diag,
			diag_stride,
			rhs,
			rhs_rs,
			rhs_cs,
			conj_rhs,
			alpha,
			width,
			Some(fork),
			None,
			None,
			Some(Domains::Team {
				slots: domains,
				storage: per_domain,
			}),
		)
	}
}

/// Like [`gemm_with`], but the parallel job tables come from `scratch` instead of being
/// allocated per call. Size the workspace with [`MilliScratch::required`]: a call whose scratch
/// is at least that long, and whose packing storage the kernel has already grown, allocates
/// nothing (a shorter scratch or a first, larger product falls back to allocating).
///
/// # Safety
///
/// The same as [`gemm_with`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_with_scratch(
	dtype: DType,
	itype: IType,

	instr: InstrSet,
	nrows: usize,
	ncols: usize,
	depth: usize,

	dst: *mut (),
	dst_rs: isize,
	dst_cs: isize,
	dst_row_idx: *const (),
	dst_col_idx: *const (),
	dst_kind: DstKind,

	beta: Accum,

	lhs: *const (),
	lhs_rs: isize,
	lhs_cs: isize,
	conj_lhs: bool,

	real_diag: *const (),
	diag_stride: isize,

	rhs: *const (),
	rhs_rs: isize,
	rhs_cs: isize,
	conj_rhs: bool,

	alpha: *const (),

	fork: &dyn Fork,
	scratch: MilliScratch<'_>,
) {
	// SAFETY: Caller upholds the `gemm_with` safety contract.
	unsafe {
		gemm_impl(
			overrides(),
			dtype, itype, instr, nrows, ncols, depth, dst, dst_rs, dst_cs, dst_row_idx, dst_col_idx, dst_kind, beta, lhs, lhs_rs, lhs_cs,
			conj_lhs, real_diag, diag_stride, rhs, rhs_rs, rhs_cs, conj_rhs, alpha,
			fork.width().max(1),
			Some(fork),
			Some(scratch),
			None,
			None,
		)
	}
}

/// Like [`gemm`], but the parallel stages run on `fork` (width `fork.width()`) instead of
/// spindle's global pool, and spindle's lock is not taken. Width 1 runs inline without forking.
///
/// # NUMA placement of the shared packing buffer
///
/// NUMA placement requires the `rayon` feature; without it the kernel runs serially and never
/// calls `fork.run`. With `rayon`, for width > 1 on Linux hosts with more than one NUMA node,
/// the calling thread's shared packed
/// LHS/RHS buffer (`MEM`) is homed deliberately instead of whichever node happens to claim the
/// first jobs (#12, #13):
///
/// * The buffer is a 2 MiB-aligned allocation. Before the product runs, one extra [`Fork::run`]
///   records the distinct NUMA node ids of the participants (through `getcpu`). They are sorted in
///   ascending order; the order in which the [`Fork`] starts its members does not matter.
/// * Fresh pages are first-touched in 2 MiB stripes by one participant of each node: stripe `s`
///   (counted from the start of the buffer) belongs to `nodes[s % nodes.len()]`. The full list
///   therefore determines every stripe deterministically.
/// * Before its first touch, the buffer is bound to the fork's nodes with `mbind(MPOL_BIND)`, which
///   also keeps automatic NUMA balancing from moving its pages. The policy stays with the buffer,
///   so later products on the same nodes make no further system call for it; growth or another set
///   of nodes maps, binds and touches a new buffer. Nothing repairs a later external `move_pages`
///   (#13).
/// * Placement is best effort: if `getcpu` cannot report every participant's node nothing is
///   placed; if `mbind` is refused first touch alone decides, and later products ask again without
///   a new buffer; a stripe whose participant left its node gets its pages from the participants
///   that pack it.
/// * Off Linux, on a single-node host, and for width <= 1 no placement runs, and a fresh buffer
///   keeps its page-sized allocation as before. A plain call using `MEM` packs into a buffer placed
///   on at most two nodes if it is large enough, and leaves its placement alone. If it is too small,
///   or placed on more nodes, it is given back and the plain call gets an ordinary buffer of its own
///   size; the next fork then places a new one of at least that size. `PRIVATE_GEMM_X86_NUMA=0` at
///   the first call disables placement for same-binary A/B measurements (see [`init`]).
/// * A thread has one buffer. Unless a plain call gives it back, the thread keeps it until it exits,
///   also after a small plain product. The size is at most the largest packing need among its
///   products through [`gemm`], [`gemm_with`] and [`gemm_with_scratch`], rounded up to whole pages,
///   or to 2 MiB when placed. A placed buffer also reserves up to 2 MiB - 4 KiB of address space for
///   its alignment, which is never touched.
/// * Up to rounding, the packing need is at most one L3 for each of the two operands. That L3 is the
///   estimate that also sets the blocking, not a guaranteed size of the hardware: on Linux it is
///   the total over the host, computed from the caches of one CPU per package, with a default where
///   they cannot be read and a lower limit. With the serial `mc` or `nc` override
///   ([`GemmOverrides`]) the need has no such bound and can grow with the product.
///
/// At depth <= 64 each claim takes a whole column strip rather than one row-adjacent tile when the
/// domain's job range has at least two output column strips per member (#13); above depth 64 this
/// applies only to wide outputs (`ncols >= 2 * nrows`) with at least four strips per member
/// (#71). `PRIVATE_GEMM_X86_STRIP_CLAIM=0` disables the strip claim for measurements.
///
/// # Safety
///
/// The same as [`gemm`]; additionally `fork` must honour the [`Fork`] contract.
// Keep the kernel operands, dimensions, strides, and workspace explicit.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_with(
	dtype: DType,
	itype: IType,

	instr: InstrSet,
	nrows: usize,
	ncols: usize,
	depth: usize,

	dst: *mut (),
	dst_rs: isize,
	dst_cs: isize,
	dst_row_idx: *const (),
	dst_col_idx: *const (),
	dst_kind: DstKind,

	beta: Accum,

	lhs: *const (),
	lhs_rs: isize,
	lhs_cs: isize,
	conj_lhs: bool,

	real_diag: *const (),
	diag_stride: isize,

	rhs: *const (),
	rhs_rs: isize,
	rhs_cs: isize,
	conj_rhs: bool,

	alpha: *const (),

	fork: &dyn Fork,
) {
	// SAFETY: Caller upholds the `gemm_with` safety contract.
	unsafe {
		gemm_impl(
			overrides(),
			dtype, itype, instr, nrows, ncols, depth, dst, dst_rs, dst_cs, dst_row_idx, dst_col_idx, dst_kind, beta, lhs, lhs_rs, lhs_cs,
			conj_lhs, real_diag, diag_stride, rhs, rhs_rs, rhs_cs, conj_rhs, alpha,
			fork.width().max(1),
			Some(fork),
			None,
			None,
			None,
		)
	}
}

/// # Safety
///
/// The CPU must support `instr`. All pointers used by the selected operation must be valid and
/// properly aligned for their declared types, shapes, and strides. Inputs must be initialized where
/// read, and output writes must not alias inputs or other accesses.
// Keep the kernel operands, dimensions, strides, and workspace explicit.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm(
	dtype: DType,
	itype: IType,

	instr: InstrSet,
	nrows: usize,
	ncols: usize,
	depth: usize,

	dst: *mut (),
	dst_rs: isize,
	dst_cs: isize,
	dst_row_idx: *const (),
	dst_col_idx: *const (),
	dst_kind: DstKind,

	beta: Accum,

	lhs: *const (),
	lhs_rs: isize,
	lhs_cs: isize,
	conj_lhs: bool,

	real_diag: *const (),
	diag_stride: isize,

	rhs: *const (),
	rhs_rs: isize,
	rhs_cs: isize,
	conj_rhs: bool,

	alpha: *const (),

	n_threads: usize,
) {
	// SAFETY: Caller upholds the `gemm` safety contract.
	unsafe {
		gemm_impl(
			overrides(),
			dtype, itype, instr, nrows, ncols, depth, dst, dst_rs, dst_cs, dst_row_idx, dst_col_idx, dst_kind, beta, lhs, lhs_rs, lhs_cs,
			conj_lhs, real_diag, diag_stride, rhs, rhs_rs, rhs_cs, conj_rhs, alpha,
			n_threads,
			None,
			None,
			None,
			None,
		)
	}
}

/// Store the value a zero-length contraction leaves in `dst` for `Accum::Replace`: the zeros of
/// the `nrows x ncols` element block, over the same entries the store epilogue writes for
/// `depth > 0`. The strides are in bytes, as `gemm_impl` normalizes them, and the orientation is
/// already normalized (the row stride is no larger in magnitude than the column stride, and the
/// index arrays match).
#[allow(clippy::too_many_arguments)]
unsafe fn zero_dst(
	dst: *mut (),
	dst_rs: isize,
	dst_cs: isize,
	dst_row_idx: *const (),
	dst_col_idx: *const (),
	dst_kind: DstKind,
	itype: IType,
	nrows: usize,
	ncols: usize,
	sizeof: usize,
) {
	// SAFETY: The caller upholds the `gemm` contract for `dst` and the index arrays; `itype`
	// selects the index width the epilogue reads the same arrays with.
	let index = |idx: *const (), i: usize| unsafe {
		match itype {
			IType::U32 => *(idx as *const u32).add(i) as isize,
			IType::U64 => *(idx as *const u64).add(i) as isize,
		}
	};

	let base = dst as *mut u8;
	for j in 0..ncols {
		// The triangle is selected by the unmapped row/column position, as in the epilogue.
		let (row_min, row_max) = match dst_kind {
			DstKind::Full => (0, nrows),
			DstKind::Lower => (j, nrows),
			DstKind::Upper => (0, (j + 1).min(nrows)),
		};

		let col = if dst_col_idx.is_null() { j as isize } else { index(dst_col_idx, j) };
		let col_offset = col * dst_cs;

		for i in row_min..row_max {
			let row = if dst_row_idx.is_null() { i as isize } else { index(dst_row_idx, i) };
			// SAFETY: In bounds by the contract, over the strides above.
			unsafe {
				core::ptr::write_bytes(base.offset(col_offset + row * dst_rs), 0, sizeof);
			}
		}
	}
}

#[allow(clippy::too_many_arguments)]
unsafe fn gemm_impl(
	ov: GemmOverrides,
	dtype: DType,
	itype: IType,

	instr: InstrSet,
	nrows: usize,
	ncols: usize,
	depth: usize,

	dst: *mut (),
	dst_rs: isize,
	dst_cs: isize,
	dst_row_idx: *const (),
	dst_col_idx: *const (),
	dst_kind: DstKind,

	beta: Accum,

	lhs: *const (),
	lhs_rs: isize,
	lhs_cs: isize,
	conj_lhs: bool,

	real_diag: *const (),
	diag_stride: isize,

	rhs: *const (),
	rhs_rs: isize,
	rhs_cs: isize,
	conj_rhs: bool,

	alpha: *const (),

	n_threads: usize,
	fork: Option<&dyn Fork>,
	mut scratch: Option<MilliScratch<'_>>,
	stack: Option<&mut [core::mem::MaybeUninit<u8>]>,
	domains: Option<Domains<'_, '_>>,
) {
	let (sizeof, cplx) = dtype_layout(dtype);
	let mut lhs_rs = lhs_rs * sizeof as isize;
	let mut lhs_cs = lhs_cs * sizeof as isize;
	let mut rhs_rs = rhs_rs * sizeof as isize;
	let mut rhs_cs = rhs_cs * sizeof as isize;
	let mut dst_rs = dst_rs * sizeof as isize;
	let mut dst_cs = dst_cs * sizeof as isize;
	let mut real_diag_stride = diag_stride * sizeof as isize;

	if nrows == 0 || ncols == 0 || (depth == 0 && beta == Accum::Add) {
		return;
	}

	let mut nrows = nrows;
	let mut ncols = ncols;

	let mut dst = dst;
	let mut dst_row_idx = dst_row_idx;
	let mut dst_col_idx = dst_col_idx;
	let mut dst_kind = dst_kind;

	let mut lhs = lhs;
	let mut conj_lhs = conj_lhs;

	let mut rhs = rhs;
	let mut conj_rhs = conj_rhs;

	let mut real_diag = real_diag;

	if dst_rs.unsigned_abs() > dst_cs.unsigned_abs() {
		use core::mem::swap;
		swap(&mut dst_rs, &mut dst_cs);
		swap(&mut dst_row_idx, &mut dst_col_idx);
		dst_kind = match dst_kind {
			DstKind::Lower => DstKind::Upper,
			DstKind::Upper => DstKind::Lower,
			DstKind::Full => DstKind::Full,
		};
		swap(&mut lhs, &mut rhs);
		swap(&mut lhs_rs, &mut rhs_cs);
		swap(&mut lhs_cs, &mut rhs_rs);
		swap(&mut conj_lhs, &mut conj_rhs);
		swap(&mut nrows, &mut ncols);
	}

	if dst_rs < 0 && dst_kind == DstKind::Full && dst_row_idx.is_null() {
		dst = dst.wrapping_byte_offset((nrows - 1) as isize * dst_rs);
		lhs = lhs.wrapping_byte_offset((nrows - 1) as isize * lhs_rs);
		dst_rs = -dst_rs;
		lhs_rs = -lhs_rs;
	}

	// A zero-length contraction contributes `alpha * 0`, so the result is the zero matrix in
	// the `Accum::Replace` case (`beta` is zero; `Accum::Add` returned above). Store it over the
	// same entries the epilogue stores for `depth > 0`, in the normalized orientation, so the
	// driver's depth loop running zero times is not visible in `dst`.
	if depth == 0 {
		// SAFETY: The caller upholds the `gemm` contract: `dst` is valid for writes of
		// `nrows x ncols` elements over the strides below, and the index arrays are valid for
		// the same extents. The swaps and the negative-stride rebase above only re-expressed
		// the same element set.
		unsafe {
			zero_dst(dst, dst_rs, dst_cs, dst_row_idx, dst_col_idx, dst_kind, itype, nrows, ncols, sizeof);
		}
		return;
	}

	if lhs_cs < 0 && depth > 0 {
		lhs = lhs.wrapping_byte_offset((depth - 1) as isize * lhs_cs);
		rhs = rhs.wrapping_byte_offset((depth - 1) as isize * rhs_rs);

		lhs_cs = -lhs_cs;
		rhs_rs = -rhs_rs;

		// The diagonal runs along the depth too: reverse it with the operands, so depth index
		// `t` still meets `diag[t]`.
		if !real_diag.is_null() {
			real_diag = real_diag.wrapping_byte_offset((depth - 1) as isize * real_diag_stride);
			real_diag_stride = -real_diag_stride;
		}
	}

	let (microkernel, pack, mr, nr, simd_len) = match (instr, dtype) {
		(InstrSet::Avx256, DType::F32) => (F32_SIMD256.as_slice(), F32_SIMDpack_256.as_slice(), 24, 4, 8),
		(InstrSet::Avx256, DType::F64) => (F64_SIMD256.as_slice(), F64_SIMDpack_256.as_slice(), 12, 4, 4),
		(InstrSet::Avx256, DType::C32) => (C32_SIMD256.as_slice(), C32_SIMDpack_256.as_slice(), 12, 4, 4),
		(InstrSet::Avx256, DType::C64) => (C64_SIMD256.as_slice(), C64_SIMDpack_256.as_slice(), 6, 4, 2),
		(InstrSet::Avx512, DType::F32) => (F32_SIMD512x4.as_slice(), F32_SIMDpack_512.as_slice(), 96, 4, 16),
		(InstrSet::Avx512, DType::F64) => {
			if nrows > 48 {
				(F64_SIMD512x4.as_slice(), F64_SIMDpack_512.as_slice(), 48, 4, 8)
			} else {
				(F64_SIMD512x8.as_slice(), F64_SIMDpack_512.as_slice(), 24, 8, 8)
			}
		},
		(InstrSet::Avx512, DType::C32) => (C32_SIMD512x4.as_slice(), C32_SIMDpack_512.as_slice(), 48, 4, 8),
		(InstrSet::Avx512, DType::C64) => (C64_SIMD512x4.as_slice(), C64_SIMDpack_512.as_slice(), 24, 4, 4),
	};

	let m = nrows;
	let n = ncols;

	assert!(n_threads <= 1 || (ov.mc.is_none() && ov.nc.is_none()), "mc/nc overrides require serial execution");
	let cache = *cache::CACHE_INFO;
	let l1 = cache[0].cache_bytes / sizeof;
	let l2 = cache[1].cache_bytes / sizeof;
	let l3 = cache[2].cache_bytes / sizeof;
	let kc_block = kc_block_for(&ov, l2);

	let (lhs_size, rhs_size) = pack_pages_for_orientation(dtype, instr, m, n, depth, n_threads > 1, &ov);

	// The packing memory: `lhs_size + rhs_size` pages, from caller-owned domain slabs
	// (`gemm_with_packing`), from the caller's stack (`gemm_with_stack`), or lazily grown in
	// this thread's `MEM`. All three hand the drivers the same capacities, so the blocking and
	// the result are the same.
	let mut run = |mem: &mut [core::mem::MaybeUninit<Page>], domain_slabs: Option<DomainPlan<'_>>| {
		let (packed_lhs, packed_rhs) = if domain_slabs.is_some() {
			(&mut [][..], &mut [][..])
		} else {
			let (packed_lhs, packed_rhs) = mem.split_at_mut(lhs_size);
			let (packed_rhs, _) = packed_rhs.split_at_mut(rhs_size);
			(packed_lhs, packed_rhs)
		};
		// Amortize packing over at least four microtiles in each direction.
		// Small/strided products continue through the general driver. The f64
		// floor is per family: 16 L2 elements on Haswell (the floor measured in
		// #9) and 128 on the Skylake client family (where the driver loses 7%
		// at 128^3, is level at 160^3 and wins from 192^3 up). The f32 floor is
		// 128 L2 elements for every admitted family (32 MiB of input; f32 is
		// level below 224^3 and wins above it).
		if instr == InstrSet::Avx256
			&& !serial_overrides_active(&ov)
			&& n_threads == 1
			&& dst_kind == DstKind::Full
			&& dst_row_idx.is_null()
			&& dst_col_idx.is_null()
			&& real_diag.is_null()
			&& lhs_cs > 0
			&& rhs_cs > 0
			&& dst_cs > 0
			&& m >= 32
			&& n >= 24
			&& depth >= 32
		{
			match dtype {
				DType::F64
					if dst_rs == 8
						&& lhs_rs == 8
						&& rhs_rs == 8
						&& m.saturating_mul(n).saturating_mul(depth)
							> l2.saturating_mul(packed_avx2::floor_factor()) =>
				{
					if let Some(driver) = packed_avx2::gemm_driver() {
						let used = driver(
							m,
							n,
							depth,
							lhs.cast(),
							lhs_cs as usize / 8,
							rhs.cast(),
							rhs_cs as usize / 8,
							dst.cast(),
							dst_cs as usize / 8,
							*alpha.cast::<f64>(),
							beta,
							packed_lhs.as_mut_ptr().cast(),
							core::mem::size_of_val(packed_lhs) / size_of::<f64>(),
							packed_rhs.as_mut_ptr().cast(),
							core::mem::size_of_val(packed_rhs) / size_of::<f64>(),
							l1,
							l2,
						);
						if used {
							record_packed_driver(depth, kc_block);
							return;
						}
					}
				},
				DType::F32
					if dst_rs == 4
						&& lhs_rs == 4
						&& rhs_rs == 4
						&& packed_avx2_f32::haswell()
						&& m.saturating_mul(n).saturating_mul(depth)
							> l2.saturating_mul(packed_avx2_f32::floor_factor()) =>
				{
					let used = packed_avx2_f32::multiply(
						m,
						n,
						depth,
						lhs.cast(),
						lhs_cs as usize / 4,
						rhs.cast(),
						rhs_cs as usize / 4,
						dst.cast(),
						dst_cs as usize / 4,
						*alpha.cast::<f32>(),
						beta,
						packed_lhs.as_mut_ptr().cast(),
						core::mem::size_of_val(packed_lhs) / size_of::<f32>(),
						packed_rhs.as_mut_ptr().cast(),
						core::mem::size_of_val(packed_rhs) / size_of::<f32>(),
						l1,
						l2,
					);
					if used {
						record_packed_driver(depth, kc_block);
						return;
					}
				},
				_ => {},
			}
		}

		let lhs = ForceSync(lhs);
		let rhs = ForceSync(rhs);
		let dst = ForceSync(dst);
		let real_diag = ForceSync(real_diag);
		let dst_row_idx = ForceSync(dst_row_idx);
		let dst_col_idx = ForceSync(dst_col_idx);
		let alpha = ForceSync(alpha);
		// SAFETY (Send/Sync): a `Fork` is not required to be `Sync`. It is only reached from `f`,
		// and `f` runs on the calling thread: directly when a fork is given, and under spindle's
		// lock (where `fork` is `None`) otherwise.
		let fork = ForceSync(fork);
		let packing = |kc: usize| {
			let tall = m >= 3 * n / 2 && m >= l3 / 64 / kc.div_ceil(64);
			let required = !real_diag.0.is_null() || lhs_rs != sizeof as isize;
			let pack_lhs = match ov.pack_a {
				PackPolicy::Auto => required || (n > 6 * nr && tall) || (n > 3 * nr * n_threads),
				PackPolicy::Always => true,
				PackPolicy::Never => required,
			};
			let pack_rhs = match ov.pack_b {
				PackPolicy::Auto => tall,
				PackPolicy::Always => true,
				PackPolicy::Never => false,
			};

			(pack_lhs, pack_rhs)
		};
		let first_kc = depth.min(kc_block);
		let first_packing = packing(first_kc);
		let tail_packing = if depth % kc_block == 0 || depth <= kc_block {
			first_packing
		} else {
			packing(depth % kc_block)
		};
		let pack_a_flags = if ov.pack_a == PackPolicy::Always { FLAGS_PACK_A_FORCE } else { 0 };
		let panel_plan = |kc: usize| {
			let f = kc.div_ceil(64);
			let l2 = l2 / 64 / f;
			let l3 = l3 / 64 / f;
			let rowmajor = n_threads <= 1 && m >= 3 * n / 2 && m >= l3;
			let small_colmajor = n_threads <= 1 && !rowmajor && m < l2 && n < l2 && ov.mc.is_none() && ov.nc.is_none();
			let plan = if small_colmajor {
				None
			} else {
				Some(plan_chunks(m, n, kc, sizeof, mr, nr, l2, l3, n_threads > 1, &ov))
			};
			(rowmajor, plan)
		};
		let mut f = || {
			let first_plan = panel_plan(first_kc);
			let (mc, nc) = first_plan.1.as_ref().map(|(rc, cc, _, _)| (rc[3], cc[3])).unwrap_or((m, n));
			LAST_USED.with(|c| {
				c.set(UsedSettings {
					pack_a: first_packing.0,
					pack_b: first_packing.1,
					pack_a_fallback: ov.pack_a == PackPolicy::Never && first_packing.0,
					pack_a_mixed: first_packing.0 != tail_packing.0,
					pack_b_mixed: first_packing.1 != tail_packing.1,
					kc: first_kc,
					mc,
					nc,
					mf: 1,
					nf: 1,
				})
			});
			let fork = { fork }.0;
			let mut k = 0;
			let mut beta = beta;
			let mut lhs = { lhs }.0;
			let mut rhs = { rhs }.0;
			let mut real_diag = { real_diag }.0;
			let dst = { dst }.0;
			while k < depth {
				let kc = Ord::min(depth - k, kc_block);

				// A short tail can change the cache-scaled layout and the packed strides.
				let ((pack_lhs, pack_rhs), (rowmajor, plan)) = if kc == first_kc {
					(first_packing, first_plan)
				} else {
					(tail_packing, panel_plan(kc))
				};

				let info = MicrokernelInfo {
					flags: match beta {
						Accum::Replace => 0,
						Accum::Add => FLAGS_ACCUM,
					} | if conj_lhs { FLAGS_CONJ_LHS } else { 0 }
						| if conj_lhs != conj_rhs { FLAGS_CONJ_NEQ } else { 0 }
						| match itype {
							IType::U32 => FLAGS_32BIT_IDX,
							IType::U64 => 0,
						} | if cplx { FLAGS_CPLX } else { 0 }
						| match dst_kind {
							DstKind::Lower => FLAGS_LOWER,
							DstKind::Upper => FLAGS_UPPER,
							DstKind::Full => 0,
						} | if rowmajor { FLAGS_ROWMAJOR } else { 0 }
						| pack_a_flags,
					depth: kc,
					lhs_rs,
					lhs_cs,
					rhs_rs,
					rhs_cs,
					alpha: { alpha }.0,
					ptr: dst,
					rs: dst_rs,
					cs: dst_cs,
					row_idx: { dst_row_idx }.0,
					col_idx: { dst_col_idx }.0,
					diag_ptr: real_diag,
					diag_stride: real_diag_stride,
				};

				match plan {
					None => {
						let microkernel = microkernel[nr - 1];
						let pack = pack[0];
						millikernel_colmajor(
							microkernel,
							pack,
							mr,
							nr,
							sizeof,
							lhs,
							if pack_lhs { packed_lhs.as_mut_ptr() as _ } else { lhs as _ },
							rhs,
							if pack_rhs { packed_rhs.as_mut_ptr() as _ } else { rhs as _ },
							nrows,
							ncols,
							&MillikernelInfo {
								lhs_rs: lhs_rs * mr as isize,
								packed_lhs_rs: if pack_lhs { (sizeof * mr * kc) as isize } else { lhs_rs * mr as isize },
								rhs_cs: rhs_cs * nr as isize,
								packed_rhs_cs: if pack_rhs { (sizeof * nr * kc) as isize } else { rhs_cs * nr as isize },
								micro: info,
							},
							&mut Position { row: 0, col: 0 },
						);
					},
					Some((row_chunk, col_chunk, packed_lhs_rs, packed_rhs_cs)) => {
						let all_lhs_rs = row_chunk.map(|m| m as isize * lhs_rs);
						let all_rhs_cs = col_chunk.map(|n| n as isize * rhs_cs);

						let lhs_need = packed_extent_bytes(m, &row_chunk, &packed_lhs_rs, simd_len, kc, sizeof);
						let rhs_need = if pack_rhs {
							packed_extent_bytes(n, &col_chunk, &packed_rhs_cs, nr, kc, sizeof)
						} else {
							0
						};
						assert!(lhs_size * size_of::<Page>() >= lhs_need);
						assert!(rhs_size * size_of::<Page>() >= rhs_need);
						if domain_slabs.is_some() {
							debug_assert!(packed_lhs_rs[..4].iter().all(|&x| x == 0));
							debug_assert!(packed_rhs_cs[..4].iter().all(|&x| x == 0));
						}

						let packed_lhs_ptr = if !pack_lhs {
							lhs as *mut ()
						} else if let Some(plan) = domain_slabs {
							plan.slabs[0].packed_lhs
						} else {
							packed_lhs.as_mut_ptr() as *mut ()
						};
						let packed_rhs_ptr = if !pack_rhs {
							rhs as *mut ()
						} else if let Some(plan) = domain_slabs {
							plan.slabs[0].packed_rhs
						} else {
							packed_rhs.as_mut_ptr() as *mut ()
						};

						// SAFETY: Packing buffers (either single-slab `packed_lhs`/`packed_rhs` or
						// per-domain `domain_slabs`) have been asserted to cover `lhs_need` and
						// `rhs_need`, and caller upholds operand pointer validity.
						unsafe {
							kernel_with(
								ov,
								n_threads,
								fork,
								scratch.as_mut(),
								domain_slabs,
								pack_lhs,
								pack_rhs,
								microkernel,
								pack,
								mr,
								nr,
								sizeof,
								lhs,
								packed_lhs_ptr,
								rhs,
								packed_rhs_ptr,
								nrows,
								ncols,
								&row_chunk,
								&col_chunk,
								&all_lhs_rs,
								&all_rhs_cs,
								if pack_lhs { &packed_lhs_rs } else { &all_lhs_rs },
								if pack_rhs { &packed_rhs_cs } else { &all_rhs_cs },
								0,
								0,
								Position { row: 0, col: 0 },
								&info,
							)
						};
					},
				}

				k += kc;
				lhs = lhs.wrapping_byte_offset(lhs_cs * kc as isize);
				rhs = rhs.wrapping_byte_offset(rhs_rs * kc as isize);
				real_diag = real_diag.wrapping_byte_offset(real_diag_stride * kc as isize);

				beta = Accum::Add;
			}
		};
		if n_threads <= 1 || fork.0.is_some() {
			// A caller-supplied executor owns its participants: no global pool lock.
			f();
		} else {
			#[cfg(feature = "rayon")]
			spindle::with_lock(n_threads, f);

			#[cfg(not(feature = "rayon"))]
			f();
		}
	};

	let needed_pages = lhs_size + rhs_size;

	if let Some(domains) = domains {
		const EMPTY_SLAB: DomainSlab = DomainSlab {
			start: 0,
			end: 0,
			packed_lhs: null_mut(),
			packed_rhs: null_mut(),
			header: null_mut(),
		};
		match domains {
			Domains::Ranges(domains) => {
				if cfg!(feature = "rayon") && n_threads > 1 {
					let mut stack_slabs = [EMPTY_SLAB; MAX_STACK_DOMAINS];
					let mut heap_slabs = Vec::new();
					let slabs: &mut [DomainSlab] = if domains.len() <= MAX_STACK_DOMAINS {
						&mut stack_slabs[..domains.len()]
					} else {
						heap_slabs.resize(domains.len(), EMPTY_SLAB);
						heap_slabs.as_mut_slice()
					};
					for (slot, dom) in slabs.iter_mut().zip(domains.iter_mut()) {
						let pages = stack_pages(dom.storage, needed_pages)
							.expect("gemm_with_packing: domain storage is shorter than gemm_packing_bytes");
						let (dom_lhs, dom_rhs) = pages.split_at_mut(lhs_size);
						*slot = DomainSlab {
							start: dom.participants.start,
							end: dom.participants.end,
							packed_lhs: dom_lhs.as_mut_ptr().cast(),
							packed_rhs: dom_rhs.as_mut_ptr().cast(),
							header: null_mut(),
						};
					}
					run(&mut [], Some(DomainPlan { slabs, slots: None }));
				} else {
					let pages = stack_pages(domains[0].storage, needed_pages)
						.expect("gemm_with_packing: domain storage is shorter than gemm_packing_bytes");
					run(pages, None);
				}
			},
			Domains::Team { slots, storage } => {
				// `TEAM_COUNTER_BYTES + nrows + ncols` bytes of header (the job counter and at
				// most one pack flag per row and per column, in either orientation) at the first
				// 64-byte boundary, then the packing pages.
				let header_bytes = TEAM_COUNTER_BYTES + nrows + ncols;
				fn carve(
					dom: &mut [core::mem::MaybeUninit<u8>],
					header_bytes: usize,
					needed_pages: usize,
				) -> (*mut u8, &mut [core::mem::MaybeUninit<Page>]) {
					let skip = dom.as_mut_ptr().align_offset(CACHE_LINE_BYTES);
					assert!(
						skip <= dom.len() && dom.len() - skip >= header_bytes,
						"gemm_team: domain storage is shorter than gemm_team_scratch(..).per_domain"
					);
					let (head, rest) = dom.split_at_mut(skip + header_bytes);
					let header = head[skip..].as_mut_ptr().cast::<u8>();
					let pages = stack_pages(rest, needed_pages).expect("gemm_team: domain storage is shorter than gemm_team_scratch(..).per_domain");
					(header, pages)
				}
				if cfg!(feature = "rayon") && n_threads > 1 {
					let mut stack_slabs = [EMPTY_SLAB; MAX_STACK_DOMAINS];
					let mut heap_slabs = Vec::new();
					let slabs: &mut [DomainSlab] = if storage.len() <= MAX_STACK_DOMAINS {
						&mut stack_slabs[..storage.len()]
					} else {
						heap_slabs.resize(storage.len(), EMPTY_SLAB);
						heap_slabs.as_mut_slice()
					};
					// Count each domain's members (in `end`), check them against every member's
					// `width`, then lay the domains' job shares out by domain index, in
					// proportion to width.
					for slot in slots {
						slabs[slot.domain].end += 1;
					}
					for (p, slot) in slots.iter().enumerate() {
						assert_eq!(
							slabs[slot.domain].end, slot.width,
							"gemm_team: participant {p} says domain {} has width {}, but it has {} participants",
							slot.domain, slot.width, slabs[slot.domain].end
						);
					}
					#[cfg(debug_assertions)]
					for (p, a) in slots.iter().enumerate() {
						for (q, b) in slots.iter().enumerate().skip(p + 1) {
							debug_assert!(
								a.domain != b.domain || a.rank != b.rank,
								"gemm_team: participants {p} and {q} share rank {} in domain {}",
								a.rank, a.domain
							);
						}
					}
					let mut acc = 0usize;
					for (slab, dom) in slabs.iter_mut().zip(storage.iter_mut()) {
						let count = slab.end;
						let (header, pages) = carve(dom, header_bytes, needed_pages);
						let (dom_lhs, dom_rhs) = pages.split_at_mut(lhs_size);
						*slab = DomainSlab {
							start: acc,
							end: acc + count,
							packed_lhs: dom_lhs.as_mut_ptr().cast(),
							packed_rhs: dom_rhs.as_mut_ptr().cast(),
							header,
						};
						acc += count;
					}
					debug_assert_eq!(acc, n_threads);
					run(&mut [], Some(DomainPlan { slabs, slots: Some(slots) }));
				} else {
					let (_, pages) = carve(&mut *storage[slots[0].domain], header_bytes, needed_pages);
					run(pages, None);
				}
			},
		}
		return;
	}

	if let Some(stack) = stack {
		let pages = stack_pages(stack, needed_pages).expect("gemm_with_stack: the stack is shorter than gemm_stack_bytes");
		run(pages, None);
		return;
	}

	let mut use_mem = |storage: &mut AlignedMem| {
		place_packing_for_fork(storage, needed_pages, fork, n_threads);
		run(storage.as_pages_mut(needed_pages), None);
	};
	MEM.with(|mem| match mem.try_borrow_mut() {
		Ok(mut storage) => use_mem(&mut storage),
		Err(_) => {
			let mut alloc = AlignedMem::new();
			use_mem(&mut alloc);
		},
	});
}

#[repr(align(4096))]
struct Page([u8; 4096]);

/// The calling thread's packing buffer (`MEM`), one per thread. It is grown by reallocating (the
/// packing contents are rewritten by every product) and is freed on thread exit. It shrinks only
/// where a product without a fork gives back a buffer placed on more than [`NUMA_KEEP_MAX_NODES`]
/// nodes. Otherwise a thread keeps it after a small product too, at the size that its most
/// demanding product needed (see [`gemm_with`] for the bound). By default it has the historical
/// page alignment and exact page size; when NUMA placement is active it is a 2 MiB aligned mapping,
/// so the 2 MiB stripes line up with transparent huge pages.
struct AlignedMem {
	ptr: *mut u8,
	bytes: usize,
	#[cfg(target_os = "linux")]
	mapping: Option<(*mut libc::c_void, usize)>,
	/// The nodes the mapping was made for.
	mask: [u64; NUMA_MASK_WORDS],
	/// Whether the mapping is bound to them.
	bound: bool,
}

impl AlignedMem {
	const fn new() -> Self {
		Self {
			ptr: core::ptr::null_mut(),
			bytes: 0,
			#[cfg(target_os = "linux")]
			mapping: None,
			mask: [0; NUMA_MASK_WORDS],
			bound: false,
		}
	}

	/// At least `pages` pages for a product without a placement of its own. A buffer that is large
	/// enough stays as it is, unless it was placed on too many nodes to be kept.
	fn ensure_pages(&mut self, pages: usize) {
		#[cfg(target_os = "linux")]
		if self.mapping.is_some() && !numa_keeps_placed(&self.mask) {
			*self = Self::new();
		}
		let need = pages * core::mem::size_of::<Page>();
		if need > self.bytes {
			let layout = core::alloc::Layout::from_size_align(need, NUMA_PAGE_BYTES).expect("packing buffer layout");
			let ptr = unsafe { std::alloc::alloc(layout) };
			if ptr.is_null() {
				std::alloc::handle_alloc_error(layout);
			}
			*self = Self { ptr, bytes: need, ..Self::new() };
		}
	}

	#[cfg(all(target_os = "linux", feature = "rayon"))]
	fn map_numa_aligned(&mut self, pages: usize) {
		*self = Self::new();
		let need = pages * core::mem::size_of::<Page>();
		let layout = core::alloc::Layout::from_size_align(need, NUMA_STRIPE_BYTES).expect("NUMA packing buffer layout");
		let bytes = layout.pad_to_align().size();
		let len = bytes.checked_add(NUMA_STRIPE_BYTES - NUMA_PAGE_BYTES).expect("NUMA packing mapping size");
		// A mapping of its own, so that the policy never applies to the allocator's memory.
		let base = unsafe {
			libc::mmap(
				core::ptr::null_mut(),
				len,
				libc::PROT_READ | libc::PROT_WRITE,
				libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
				-1,
				0,
			)
		};
		if base == libc::MAP_FAILED {
			std::alloc::handle_alloc_error(layout);
		}
		let offset = (base as usize).wrapping_neg() & (NUMA_STRIPE_BYTES - 1);
		// SAFETY: the Linux x86 mapping is page-aligned; offset fits the reserved padding.
		let ptr = unsafe { base.cast::<u8>().add(offset) };
		*self = Self { ptr, bytes, mapping: Some((base, len)), ..Self::new() };
	}

	fn as_pages_mut(&mut self, pages: usize) -> &mut [core::mem::MaybeUninit<Page>] {
		if pages == 0 {
			return &mut [];
		}
		debug_assert!(self.capacity() >= pages);
		// SAFETY: `ensure_pages`/`map_numa_aligned` allocated at least `pages` pages aligned to
		// `Page`, and uninitialised bytes are valid `MaybeUninit<Page>`.
		unsafe { core::slice::from_raw_parts_mut(self.ptr.cast::<core::mem::MaybeUninit<Page>>(), pages) }
	}

	fn capacity(&self) -> usize {
		self.bytes / core::mem::size_of::<Page>()
	}
}

impl Drop for AlignedMem {
	fn drop(&mut self) {
		#[cfg(target_os = "linux")]
		if let Some((base, len)) = self.mapping {
			// SAFETY: this is the original live mapping returned by mmap.
			unsafe { libc::munmap(base, len) };
			return;
		}
		if !self.ptr.is_null() {
			let old = core::alloc::Layout::from_size_align(self.bytes, NUMA_PAGE_BYTES).expect("old packing buffer layout");
			// SAFETY: `self.ptr` was allocated with `old` in `ensure_pages`.
			unsafe { std::alloc::dealloc(self.ptr, old) };
		}
	}
}

thread_local! {
	static MEM: RefCell<AlignedMem> = const { RefCell::new(AlignedMem::new()) };
}

#[inline]
const fn dtype_layout(dtype: DType) -> (usize, bool) {
	match dtype {
		DType::F32 => (4, false),
		DType::F64 => (8, false),
		DType::C32 => (8, true),
		DType::C64 => (16, true),
	}
}

#[inline]
const fn kernel_geometry(instr: InstrSet, dtype: DType, nrows: usize) -> (usize, usize, usize) {
	match (instr, dtype) {
		(InstrSet::Avx256, DType::F32) => (24, 4, 8),
		(InstrSet::Avx256, DType::F64) => (12, 4, 4),
		(InstrSet::Avx256, DType::C32) => (12, 4, 4),
		(InstrSet::Avx256, DType::C64) => (6, 4, 2),
		(InstrSet::Avx512, DType::F32) => (96, 4, 16),
		(InstrSet::Avx512, DType::F64) => {
			if nrows > 48 {
				(48, 4, 8)
			} else {
				(24, 8, 8)
			}
		},
		(InstrSet::Avx512, DType::C32) => (48, 4, 8),
		(InstrSet::Avx512, DType::C64) => (24, 4, 4),
	}
}

/// Computes the 5-level blocking hierarchy and packed strides used by `kernel_imp`.
#[allow(clippy::too_many_arguments)]
fn plan_chunks(
	m: usize,
	n: usize,
	kc: usize,
	sizeof: usize,
	mr: usize,
	nr: usize,
	l2_r: usize,
	l3_r: usize,
	parallel: bool,
ov: &GemmOverrides,
) -> ([usize; 5], [usize; 5], [isize; 5], [isize; 5]) {
	let (row_chunk, col_chunk) = if parallel {
		([m, m, m, l3_r / 16 * 16, mr], [n, n, n, l3_r / 16 * 16, nr])
	} else {
		([m, l3_r, l2_r, l2_r / 2, mr], [n, 2 * l3_r, l3_r / 2, l2_r, nr])
	};

	let mut row_chunk = row_chunk.map(|r| if r == mr { mr } else { r.next_multiple_of(16) });
	let mut col_chunk = col_chunk.map(|c| c.next_multiple_of(nr));

	let q = row_chunk.len();
	for i in (1..q - 1).rev() {
		if row_chunk[i - 1] > l3_r / 2 && row_chunk[i - 1] < l3_r {
			row_chunk[i - 1] = l3_r / 2;
		}
		if row_chunk[i - 1] >= l3_r {
			row_chunk[i - 1] = Ord::min(row_chunk[i - 1], 2 * row_chunk[i]);
		}
		// this step is the last one because we want to enforce that the chunk size is at least
		// as large as the ones that are nested within it
		row_chunk[i - 1] = Ord::max(row_chunk[i - 1].next_multiple_of(row_chunk[i]), row_chunk[i]);
	}
	for i in (1..q - 1).rev() {
		if col_chunk[i - 1] > l3_r / 2 && col_chunk[i - 1] < l3_r {
			col_chunk[i - 1] = l3_r / 2;
		}
		if col_chunk[i - 1] >= l3_r {
			col_chunk[i - 1] = Ord::min(col_chunk[i - 1], 2 * col_chunk[i]);
		}
		col_chunk[i - 1] = Ord::max(col_chunk[i - 1].next_multiple_of(col_chunk[i]), col_chunk[i]);
	}

	if !parallel {
		if let Some(v) = ov.mc {
			// The serial blocking knob mc is the innermost macro row block (level 3, just above
			// mr). Keep the nesting invariant by rounding it to mr and lifting every outer
			// level to a multiple of the next inner one.
			let forced = v.max(mr).div_ceil(mr) * mr;
			row_chunk[3] = forced;
			for i in (1..4).rev() {
				let inner = row_chunk[i];
				row_chunk[i - 1] = row_chunk[i - 1].max(inner).div_ceil(inner) * inner;
			}
			debug_assert!((0..4).all(|i| row_chunk[i] % row_chunk[i + 1] == 0));
		}
		if let Some(v) = ov.nc {
			let forced = v.max(nr).div_ceil(nr) * nr;
			col_chunk[3] = forced;
			for i in (1..4).rev() {
				let inner = col_chunk[i];
				col_chunk[i - 1] = col_chunk[i - 1].max(inner).div_ceil(inner) * inner;
			}
			debug_assert!((0..4).all(|i| col_chunk[i] % col_chunk[i + 1] == 0));
		}
	}

	let mut packed_lhs_rs = row_chunk.map(|x| if x > l3_r / 2 { 0 } else { (x * kc * sizeof) as isize });
	let mut packed_rhs_cs = col_chunk.map(|x| if x > l3_r / 2 { 0 } else { (x * kc * sizeof) as isize });
	packed_lhs_rs[0] = 0;
	packed_rhs_cs[0] = 0;
	(row_chunk, col_chunk, packed_lhs_rs, packed_rhs_cs)
}

/// Exact maximum byte extent `kernel_imp` writes/reads in one packed operand buffer for
/// `extent` rows (or columns), given the 5-level `chunks` and packed `strides`.
fn packed_extent_bytes(extent: usize, chunks: &[usize; 5], strides: &[isize; 5], leaf_align: usize, kc: usize, sizeof: usize) -> usize {
	fn rec(d: usize, ext: usize, chunks: &[usize; 5], strides: &[isize; 5], leaf_align: usize, kc: usize, sizeof: usize) -> usize {
		if ext == 0 {
			return 0;
		}
		if d == 4 {
			return ext.next_multiple_of(leaf_align) * kc * sizeof;
		}
		let c = chunks[d];
		if strides[d] == 0 {
			rec(d + 1, ext.min(c), chunks, strides, leaf_align, kc, sizeof)
		} else {
			let full = ext / c;
			let rem = ext % c;
			let stride = strides[d] as usize;
			let mut best = 0;
			if full > 0 {
				best = best.max((full - 1) * stride + rec(d + 1, c, chunks, strides, leaf_align, kc, sizeof));
			}
			if rem > 0 {
				best = best.max(full * stride + rec(d + 1, rem, chunks, strides, leaf_align, kc, sizeof));
			}
			best
		}
	}
	rec(0, extent, chunks, strides, leaf_align, kc, sizeof)
}

/// The L3 upper cap on packed lhs and packed rhs pages for elements of `sizeof` bytes and
/// register blocks `nr` columns wide: one L3 each (lhs rounded to 16 rows, rhs to `nr` columns).
fn pack_pages_l3_cap(sizeof: usize, nr: usize) -> (usize, usize) {
	let l3 = cache::CACHE_INFO[2].cache_bytes / sizeof;
	let lhs_size = (l3.next_multiple_of(16) * sizeof).div_ceil(size_of::<Page>());
	let rhs_size = (l3.next_multiple_of(nr) * sizeof).div_ceil(size_of::<Page>());
	(lhs_size, rhs_size)
}

/// Shape-dependent `(lhs_pages, rhs_pages)` required for one orientation `(m, n, depth)` of a
/// product of `dtype` with `instr`, in single-threaded (`parallel == false`) or parallel
/// (`parallel == true`) execution.
fn pack_pages_for_orientation(dtype: DType, instr: InstrSet, m: usize, n: usize, depth: usize, parallel: bool, ov: &GemmOverrides) -> (usize, usize) {
	if m == 0 || n == 0 || depth == 0 {
		return (0, 0);
	}
	let (sizeof, _) = dtype_layout(dtype);
	let (mr, nr, simd_len) = kernel_geometry(instr, dtype, m);
	let cache = *cache::CACHE_INFO;
	let l1 = cache[0].cache_bytes / sizeof;
	let l2 = cache[1].cache_bytes / sizeof;
	let l3 = cache[2].cache_bytes / sizeof;
	let kc_block = kc_block_for(ov, l2);
	let pack_b_always = ov.pack_b == PackPolicy::Always;
	let overridden_blocking = !parallel && (ov.mc.is_some() || ov.nc.is_some());

	let mut lhs_bytes = 0usize;
	let mut rhs_bytes = 0usize;

	let kc_main = depth.min(kc_block);
	let kc_tail = if depth > kc_block { depth % kc_block } else { 0 };
	for kc in [kc_main, kc_tail] {
		if kc == 0 {
			continue;
		}
		let f = kc.div_ceil(64);
		let l2_r = l2 / 64 / f;
		let l3_r = l3 / 64 / f;
		let tall = m >= 3 * n / 2 && m >= l3_r;
		let small_colmajor = !parallel && !tall && m < l2_r && n < l2_r && !overridden_blocking;
		if small_colmajor {
			lhs_bytes = lhs_bytes.max(m.next_multiple_of(simd_len) * kc * sizeof);
			if pack_b_always {
				rhs_bytes = rhs_bytes.max(n.next_multiple_of(nr) * kc * sizeof);
			}
		} else {
			let (row_chunk, col_chunk, packed_lhs_rs, packed_rhs_cs) = plan_chunks(m, n, kc, sizeof, mr, nr, l2_r, l3_r, parallel, ov);
			lhs_bytes = lhs_bytes.max(packed_extent_bytes(m, &row_chunk, &packed_lhs_rs, simd_len, kc, sizeof));
			if tall || pack_b_always {
				rhs_bytes = rhs_bytes.max(packed_extent_bytes(n, &col_chunk, &packed_rhs_cs, nr, kc, sizeof));
			}
		}
	}

	let mut lhs_pages = lhs_bytes.div_ceil(size_of::<Page>());
	let mut rhs_pages = rhs_bytes.div_ceil(size_of::<Page>());

	// Single-threaded AVX2 packed f64/f32 drivers use their own L1/L2-derived panel sizing plus
	// accumulator partials; include their exact requirement (capped at the L3 slab) whenever the
	// shape passes their dispatch gate, so `gemm_with_stack` chooses the exact same blocking as
	// `gemm` on Haswell, Skylake, and Raptor Lake hosts.
	if !parallel && !serial_overrides_active(ov) && instr == InstrSet::Avx256 && m >= 32 && n >= 24 && depth >= 32 {
		let (cap_lhs, cap_rhs) = pack_pages_l3_cap(sizeof, nr);
		let cap_lhs_elems = cap_lhs * size_of::<Page>() / sizeof;
		let cap_rhs_elems = cap_rhs * size_of::<Page>() / sizeof;
		match dtype {
			DType::F64 if m.saturating_mul(n).saturating_mul(depth) > l2.saturating_mul(packed_avx2::floor_factor()) => {
				// packed_avx2::multiply (MR = 8, NR = 6)
				let kc_a = (l1 / 14 * 2 / 3 / 16 * 16).max(16).min(depth);
				let mc_a = l2 / kc_a / 2 / 8 * 8;
				let row_pitch = m.next_multiple_of(8);
				let split = depth.min(DEPTH_BLOCK) > kc_a;
				let a_elems = mc_a
					.saturating_mul(kc_a)
					.saturating_add(if split { row_pitch.saturating_mul(n.next_multiple_of(6)) } else { 0 })
					.min(cap_lhs_elems);
				let b_elems = n.next_multiple_of(6).saturating_mul(kc_a).min(cap_rhs_elems);
				lhs_pages = lhs_pages.max((a_elems * sizeof).div_ceil(size_of::<Page>()));
				rhs_pages = rhs_pages.max((b_elems * sizeof).div_ceil(size_of::<Page>()));

				// packed_avx2::stream_rhs::multiply (MR = 8, depth <= DEPTH_BLOCK + 1)
				if depth <= DEPTH_BLOCK + 1 {
					let d_s = depth.min(DEPTH_BLOCK);
					let pitch = 8 * d_s;
					let ways = cache[1].associativity;
					let ways_room = if ways >= 4 { l2 / ways } else { 0 };
					let block_rows = ((l2 / 2).saturating_sub(ways_room) / pitch).max(1) * 8;
					let s_a_elems = 2usize.saturating_mul(block_rows).saturating_mul(d_s).max(pitch).min(cap_lhs_elems);
					let s_b_elems = (2 * d_s).min(cap_rhs_elems);
					lhs_pages = lhs_pages.max((s_a_elems * sizeof).div_ceil(size_of::<Page>()));
					rhs_pages = rhs_pages.max((s_b_elems * sizeof).div_ceil(size_of::<Page>()));
				}
			},
			DType::F32 if m.saturating_mul(n).saturating_mul(depth) > l2.saturating_mul(packed_avx2_f32::floor_factor()) => {
				// packed_avx2_f32::multiply (MR = 16, NR = 6)
				let kc_a = (l1 / 22 * 2 / 3 / 16 * 16).max(16).min(depth);
				let mc_a = l2 / kc_a / 2 / 16 * 16;
				let row_pitch = m.next_multiple_of(16);
				let split = depth.min(DEPTH_BLOCK) > kc_a;
				let a_elems = mc_a
					.saturating_mul(kc_a)
					.saturating_add(if split { row_pitch.saturating_mul(n.next_multiple_of(6)) } else { 0 })
					.min(cap_lhs_elems);
				let b_elems = n.next_multiple_of(6).saturating_mul(kc_a).min(cap_rhs_elems);
				lhs_pages = lhs_pages.max((a_elems * sizeof).div_ceil(size_of::<Page>()));
				rhs_pages = rhs_pages.max((b_elems * sizeof).div_ceil(size_of::<Page>()));
			},
			_ => {},
		}
	}

	(lhs_pages, rhs_pages)
}

/// `count` pages at the first page boundary of `stack`, or `None` when it is too short.
fn stack_pages(stack: &mut [core::mem::MaybeUninit<u8>], count: usize) -> Option<&mut [core::mem::MaybeUninit<Page>]> {
	if count == 0 {
		return Some(&mut []);
	}
	let skip = stack.as_mut_ptr().align_offset(align_of::<Page>());
	let bytes = count.checked_mul(size_of::<Page>())?;
	if skip > stack.len() || stack.len() - skip < bytes {
		return None;
	}
	// SAFETY: `skip + count * 4096 <= stack.len()`, the start is aligned for `Page`, and a
	// `MaybeUninit<Page>` is valid for any bytes, initialised or not; the slice borrows `stack`.
	Some(unsafe { core::slice::from_raw_parts_mut(stack.as_mut_ptr().add(skip).cast(), count) })
}

/// Bytes of caller memory [`gemm_with_stack`] needs for a `nrows x ncols` product of depth
/// `depth` of `dtype` with `instr`: a monotone upper bound on the exact packing pages for one
/// thread plus 4095 bytes to align them to a page boundary, so any `&mut [MaybeUninit<u8>]` of
/// this length suffices regardless of alignment, strides, or orientation (the kernel may
/// transpose the product).
///
/// The value never decreases as `nrows`, `ncols`, or `depth` grows: it is computed in a
/// shape-independent number of steps from the same cache sizes and CPU checks as the kernel, so
/// one stack sized for the largest product serves every smaller product too
/// (t4a-private-gemm-x86#37, #47). It is the same query as [`gemm_stack_bound`].
///
/// Small shapes stay small (each packed operand is bounded by the rows or columns it can
/// hold; `64 x 64 x 64` asks for tens of KiB, well under L2), while large shapes are bounded by
/// the L3-derived blocking of [`gemm`]. The query covers the current run-time overrides of
/// [`GemmOverrides`]. Returns `0` when `nrows == 0 || ncols == 0 || depth == 0`.
pub fn gemm_stack_bytes(dtype: DType, instr: InstrSet, nrows: usize, ncols: usize, depth: usize) -> usize {
	gemm_stack_bound(dtype, instr, nrows, ncols, depth)
}

/// Single-threaded `(lhs_pages, rhs_pages)` upper bound for every orientation-`(m, n, depth)`
/// product with `m <= a`, `n <= b`, `depth <= k` (all three non-zero): each term bounds one
/// branch of [`pack_pages_for_orientation`] with `parallel == false`, is non-decreasing in
/// `a`, `b` and `k`, and the number of steps does not depend on the shape (at most eight depth
/// classes, two kernel geometries).
fn pack_pages_bound_for_orientation(dtype: DType, instr: InstrSet, a: usize, b: usize, k: usize, ov: &GemmOverrides) -> (usize, usize) {
	let (sizeof, _) = dtype_layout(dtype);
	let cache = *cache::CACHE_INFO;
	let l1 = cache[0].cache_bytes / sizeof;
	let l2 = cache[1].cache_bytes / sizeof;
	let l3 = cache[2].cache_bytes / sizeof;

	let mut lhs_bytes = 0usize;
	let mut rhs_bytes = 0usize;

	// Generic driver. Every depth block `kc` of a product of depth `<= k` is at most
	// `kc_max = min(k, DEPTH_BLOCK)`, and the blocking depends on `kc` only through
	// `f = ceil(kc / 64)`; inside one class `f`, the extent grows with `kc`, so its largest
	// member `min(kc_max, 64 f)` bounds the class.
	//
	// Rows: the outermost level has a zero packed stride, so `packed_extent_bytes` covers
	// `min(m, row_chunk[0])` rows, rounded up to `mr` (every chunk is a multiple of the next,
	// down to `mr`, and `simd_len` divides `mr`). `row_chunk[0]` is `m` itself up to `l3_r / 2`
	// rows and otherwise at most `max(l3_r / 2 rounded up to row_chunk[1], 2 row_chunk[1])`;
	// each following level whose chunk exceeds `l3_r / 2` also has a zero stride and caps the
	// rows at its chunk. `row_chunk[1..]` does not depend on `m`. The small column-major path packs
	// `m < l2_r` rows rounded up to `simd_len`. The packed rhs is the same with columns, and exists
	// only for a tall product (`m >= l3_r` and `3 n <= 2 m`).
	let kc_block = kc_block_for(ov, l2);
	let pack_b_always = ov.pack_b == PackPolicy::Always;
	let kc_max = k.min(kc_block);
	// Avx512 f64 switches geometry at 48 rows; both are covered.
	let geometries = [kernel_geometry(instr, dtype, 0), kernel_geometry(instr, dtype, usize::MAX)];
	for f in 1..=kc_max.div_ceil(64) {
		let kc = kc_max.min(64 * f);
		let l2_r = l2 / 64 / f;
		let l3_r = l3 / 64 / f;
		for &(mr, nr, _) in &geometries {
			let (row_chunk, col_chunk, _, _) = plan_chunks(1, 1, kc, sizeof, mr, nr, l2_r, l3_r, false, ov);
			let cap = |chunk: &[usize; 5]| {
				let c1 = chunk[1];
				let mut cap = (l3_r / 2).max(c1.saturating_mul(2)).max((l3_r / 2).next_multiple_of(c1));
				// Levels with a zero packed stride (chunk above `l3_r / 2`) only narrow the
				// extent passed down to the first level that has a stride.
				for &c in &chunk[1..4] {
					if c <= l3_r / 2 {
						break;
					}
					cap = cap.min(c);
				}
				cap
			};
			let rows = if ov.mc.is_some() {
				a.next_multiple_of(row_chunk[3]).next_multiple_of(mr)
			} else {
				a.min(cap(&row_chunk).max(l2_r)).next_multiple_of(mr)
			};
			lhs_bytes = lhs_bytes.max(rows.saturating_mul(kc).saturating_mul(sizeof));
			if a >= l3_r || pack_b_always {
				// `m >= 3 n / 2` (integer division) admits `n <= (2 m + 1) / 3`.
				let tall_cols = b.min((2 * a + 1) / 3);
				let limit = if pack_b_always { b } else { tall_cols };
				let cols = if ov.nc.is_some() {
					limit.next_multiple_of(col_chunk[3]).next_multiple_of(nr)
				} else {
					limit.min(cap(&col_chunk)).next_multiple_of(nr)
				};
				rhs_bytes = rhs_bytes.max(cols.saturating_mul(kc).saturating_mul(sizeof));
			}
		}
	}

	// Single-threaded AVX2 packed drivers. Their gate (`m >= 32`, `n >= 24`, `depth >= 32`,
	// `m n depth` above the floor) only gets easier to pass as the shape grows, so it is tested
	// at `(a, b, k)`; their sizes are bounded from above by shape-free or growing terms.
	if !serial_overrides_active(ov) && instr == InstrSet::Avx256 && a >= 32 && b >= 24 && k >= 32 {
		let (cap_lhs, cap_rhs) = pack_pages_l3_cap(sizeof, kernel_geometry(instr, dtype, a).1);
		let cap_lhs_bytes = cap_lhs * size_of::<Page>();
		let cap_rhs_bytes = cap_rhs * size_of::<Page>();
		let mnk = a.saturating_mul(b).saturating_mul(k);
		// (MR, l1 divisor, floor factor) of packed_avx2{,_f32}::multiply.
		let driver = match dtype {
			DType::F64 => Some((8usize, 14usize, packed_avx2::floor_factor())),
			DType::F32 => Some((16, 22, packed_avx2_f32::floor_factor())),
			_ => None,
		};
		if let Some((mr_a, l1_div, floor)) = driver {
			if mnk > l2.saturating_mul(floor) {
				// `kc_a = min(KA, depth)`, `mc_a kc_a <= l2 / 2`; the row-pitch partials exist
				// only when the depth block exceeds `kc_a`, i.e. for `depth > KA`.
				let ka = (l1 / l1_div * 2 / 3 / 16 * 16).max(16);
				let split = k.min(DEPTH_BLOCK) > ka.min(k);
				let a_elems = (l2 / 2).saturating_add(if split {
					a.next_multiple_of(mr_a).saturating_mul(b.next_multiple_of(6))
				} else {
					0
				});
				let b_elems = b.next_multiple_of(6).saturating_mul(ka.min(k));
				lhs_bytes = lhs_bytes.max(a_elems.saturating_mul(sizeof).min(cap_lhs_bytes));
				rhs_bytes = rhs_bytes.max(b_elems.saturating_mul(sizeof).min(cap_rhs_bytes));

				if dtype == DType::F64 {
					// packed_avx2::stream_rhs::multiply: `2 block_rows d_s <= 2 max(room, 8 d_s)`
					// with `d_s = min(depth, DEPTH_BLOCK)`.
					let d_s = k.min(DEPTH_BLOCK);
					let ways = cache[1].associativity;
					let ways_room = if ways >= 4 { l2 / ways } else { 0 };
					let room = (l2 / 2).saturating_sub(ways_room);
					let s_a_elems = 2 * room.max(8 * d_s);
					lhs_bytes = lhs_bytes.max(s_a_elems.saturating_mul(sizeof).min(cap_lhs_bytes));
					rhs_bytes = rhs_bytes.max((2 * d_s * sizeof).min(cap_rhs_bytes));
				}
			}
		}
	}

	(lhs_bytes.div_ceil(size_of::<Page>()), rhs_bytes.div_ceil(size_of::<Page>()))
}

/// An upper bound on the exact stack requirement of every product of at most
/// `nrows x ncols x depth`, for callers that size one stack for many products
/// (t4a-private-gemm-x86#37, #47). It is the same query as [`gemm_stack_bytes`].
///
/// The bound is:
/// - at least the exact packing pages of every `m x n x k` product with `m <= nrows`, `n <= ncols`,
///   `k <= depth`, so a stack of this length serves [`gemm_with_stack`] for all of them;
/// - non-decreasing in each of `nrows`, `ncols` and `depth`;
/// - computed in a number of steps that does not depend on the shape, from the same cache sizes and
///   CPU checks as the kernel, so it is valid on the host that runs the product.
///
/// Small shapes stay small (each packed operand is bounded by the rows or columns it can
/// hold); large shapes are bounded by the L3-derived blocking. Returns `0` when any argument
/// is `0`.
pub fn gemm_stack_bound(dtype: DType, instr: InstrSet, nrows: usize, ncols: usize, depth: usize) -> usize {
	gemm_stack_bound_with(dtype, instr, nrows, ncols, depth, &overrides())
}

fn gemm_stack_bound_with(dtype: DType, instr: InstrSet, nrows: usize, ncols: usize, depth: usize, ov: &GemmOverrides) -> usize {
	if nrows == 0 || ncols == 0 || depth == 0 {
		return 0;
	}
	let (l1, r1) = pack_pages_bound_for_orientation(dtype, instr, nrows, ncols, depth, ov);
	let (l2, r2) = pack_pages_bound_for_orientation(dtype, instr, ncols, nrows, depth, ov);
	let pages = (l1 + r1).max(l2 + r2);
	pages * size_of::<Page>() + (align_of::<Page>() - 1)
}

/// Parallel (`parallel == true`) `(lhs_pages, rhs_pages)` upper bound for every
/// orientation-`(m, n, depth)` product with `m <= a`, `n <= b`, `depth <= k` (all three
/// non-zero), non-decreasing in `a`, `b` and `k`, in a number of steps that does not depend on
/// the shape.
///
/// In the parallel plan the first three levels hold `m` (`n`) itself or more and level 3 holds
/// `c3 = l3_r / 16 * 16` rows, a value that does not depend on `m`; every level above it is
/// at least `c3`. When `c3 > l3_r / 2`, levels 0 to 3 all have a zero packed stride, so the
/// packed extent is `min(m, c3)` rounded up to the leaf alignment (which divides `mr`; `nr`
/// for the rhs). Otherwise (an L3 of a few KiB), each level with a stride adds at most one
/// partial leaf, so `m + mr` rows bound it. The depth classes and the two kernel geometries are
/// covered as in [`pack_pages_bound_for_orientation`].
fn pack_pages_par_bound_for_orientation(dtype: DType, instr: InstrSet, a: usize, b: usize, k: usize, ov: &GemmOverrides) -> (usize, usize) {
	let (sizeof, _) = dtype_layout(dtype);
	let cache = *cache::CACHE_INFO;
	let l2 = cache[1].cache_bytes / sizeof;
	let l3 = cache[2].cache_bytes / sizeof;

	let mut lhs_bytes = 0usize;
	let mut rhs_bytes = 0usize;
	let kc_block = kc_block_for(ov, l2);
	let pack_b_always = ov.pack_b == PackPolicy::Always;
	let kc_max = k.min(kc_block);
	let geometries = [kernel_geometry(instr, dtype, 0), kernel_geometry(instr, dtype, usize::MAX)];
	for f in 1..=kc_max.div_ceil(64) {
		let kc = kc_max.min(64 * f);
		let l2_r = l2 / 64 / f;
		let l3_r = l3 / 64 / f;
		for &(mr, nr, _) in &geometries {
			let (row_chunk, col_chunk, _, _) = plan_chunks(1, 1, kc, sizeof, mr, nr, l2_r, l3_r, true, ov);
			let extent = |x: usize, c3: usize, leaf: usize| {
				if c3 > l3_r / 2 {
					x.min(c3).next_multiple_of(leaf)
				} else {
					x.saturating_add(leaf)
				}
			};
			let rows = extent(a, row_chunk[3], mr);
			lhs_bytes = lhs_bytes.max(rows.saturating_mul(kc).saturating_mul(sizeof));
			// The packed rhs exists for a tall product (`m >= l3_r` and `3 n / 2 <= m`), or when
			// the run-time override asks for packing B on every shape.
			if a >= l3_r || pack_b_always {
				let tall_cols = b.min((2 * a + 1) / 3);
				let cols = if pack_b_always { b } else { tall_cols };
				let cols = extent(cols, col_chunk[3], nr);
				rhs_bytes = rhs_bytes.max(cols.saturating_mul(kc).saturating_mul(sizeof));
			}
		}
	}
	(lhs_bytes.div_ceil(size_of::<Page>()), rhs_bytes.div_ceil(size_of::<Page>()))
}

/// An upper bound on the exact per-domain packing storage of every product of at most
/// `nrows x ncols x depth`, for callers that size one per-domain slab for many products on the
/// parallel path ([`gemm_with_packing`]; t4a-private-gemm-x86#37, #47). It is the same query as
/// [`gemm_packing_bytes`].
///
/// It is at least the exact requirement of every `m x n x k` product with `m <= nrows`,
/// `n <= ncols`, `k <= depth`, non-decreasing in each argument, and computed in a number of
/// steps that does not depend on the shape. It covers both orientations and both parallel and
/// inline execution. Returns `0` when any argument is `0`.
pub fn gemm_packing_bound(dtype: DType, instr: InstrSet, nrows: usize, ncols: usize, depth: usize) -> usize {
	gemm_packing_bound_with(dtype, instr, nrows, ncols, depth, &overrides())
}

fn gemm_packing_bound_with(dtype: DType, instr: InstrSet, nrows: usize, ncols: usize, depth: usize, ov: &GemmOverrides) -> usize {
	if nrows == 0 || ncols == 0 || depth == 0 {
		return 0;
	}
	let mut pages = 0usize;
	for (a, b) in [(nrows, ncols), (ncols, nrows)] {
		let (l, r) = pack_pages_bound_for_orientation(dtype, instr, a, b, depth, ov);
		let (lp, rp) = pack_pages_par_bound_for_orientation(dtype, instr, a, b, depth, ov);
		pages = pages.max(l + r).max(lp + rp);
	}
	pages * size_of::<Page>() + (align_of::<Page>() - 1)
}

/// Bytes of caller-supplied packing storage each [`PackDomain`] needs in [`gemm_with_packing`]
/// for a `nrows x ncols` product of depth `depth` of `dtype` with `instr`.
///
/// A monotone upper bound covering both orientations (the kernel may transpose the product) and
/// both parallel (`fork.width() > 1`) and inline (`fork.width() <= 1`) execution, including
/// 4095 bytes of page-alignment padding so any `&mut [MaybeUninit<u8>]` of this length suffices.
/// Because it never decreases as the shape grows, one slab per domain sized for the largest
/// product serves every smaller product too ([`gemm_packing_bound`] is the same query). Small
/// shapes ask only for what their blocking packs; large shapes keep the L3-bounded blocking of
/// [`gemm_with`]. Returns `0` when `nrows == 0 || ncols == 0 || depth == 0`.
pub fn gemm_packing_bytes(dtype: DType, instr: InstrSet, nrows: usize, ncols: usize, depth: usize) -> usize {
	gemm_packing_bound(dtype, instr, nrows, ncols, depth)
}

/// [`gemm`] on one thread, with the packing memory taken from `stack` instead of the
/// thread-local buffer: the call does not allocate, from a thread's first call on, provided
/// `stack` holds [`gemm_stack_bytes`] bytes. It runs the same drivers with the same blocking as
/// [`gemm`] with `n_threads == 1`, so the result is bit-for-bit the same.
///
/// # Safety
///
/// The same as [`gemm`].
///
/// # Panics
///
/// When `stack` is shorter than [`gemm_stack_bytes`]`(dtype, instr, nrows, ncols, depth)`,
/// before `dst` is written.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_with_stack(
	dtype: DType,
	itype: IType,

	instr: InstrSet,
	nrows: usize,
	ncols: usize,
	depth: usize,

	dst: *mut (),
	dst_rs: isize,
	dst_cs: isize,
	dst_row_idx: *const (),
	dst_col_idx: *const (),
	dst_kind: DstKind,

	beta: Accum,

	lhs: *const (),
	lhs_rs: isize,
	lhs_cs: isize,
	conj_lhs: bool,

	real_diag: *const (),
	diag_stride: isize,

	rhs: *const (),
	rhs_rs: isize,
	rhs_cs: isize,
	conj_rhs: bool,

	alpha: *const (),

	stack: &mut [core::mem::MaybeUninit<u8>],
) {
	let ov = overrides();
	assert!(
		stack.len() >= gemm_stack_bound_with(dtype, instr, nrows, ncols, depth, &ov),
		"gemm_with_stack: the stack is shorter than gemm_stack_bytes"
	);
	// SAFETY: Caller upholds the `gemm` safety contract, and `stack` holds at least
	// `gemm_stack_bytes` bytes.
	unsafe {
		gemm_impl(
			ov,
			dtype, itype, instr, nrows, ncols, depth, dst, dst_rs, dst_cs, dst_row_idx, dst_col_idx, dst_kind, beta, lhs, lhs_rs, lhs_cs,
			conj_lhs, real_diag, diag_stride, rhs, rhs_rs, rhs_cs, conj_rhs, alpha,
			1,
			None,
			None,
			Some(stack),
			None,
		)
	}
}

/// # Safety
///
/// The caller must provide compatible microkernel and pack routines for the CPU, valid tile and
/// stride metadata, and aligned buffers covering all accessed tiles. Output and workspace writes
/// must not conflict with other accesses.
// Keep the kernel operands, dimensions, strides, and workspace explicit.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kernel(
	n_threads: usize,
	microkernel: &[unsafe extern "C" fn()],
	pack: &[unsafe extern "C" fn()],

	mr: usize,
	nr: usize,
	sizeof: usize,

	lhs: *const (),
	packed_lhs: *mut (),

	rhs: *const (),
	packed_rhs: *mut (),

	nrows: usize,
	ncols: usize,

	row_chunk: &[usize],
	col_chunk: &[usize],
	lhs_rs: &[isize],
	rhs_cs: &[isize],
	packed_lhs_rs: &[isize],
	packed_rhs_cs: &[isize],

	row: usize,
	col: usize,

	pos: Position,
	info: &MicrokernelInfo,
) {
	// SAFETY: Caller upholds the `kernel` safety contract.
	unsafe {
		kernel_with(
			overrides(),
			n_threads,
			None,
			None,
			None,
			!core::ptr::eq(packed_lhs, lhs),
			!core::ptr::eq(packed_rhs, rhs),
			microkernel,
			pack,
			mr,
			nr,
			sizeof,
			lhs,
			packed_lhs,
			rhs,
			packed_rhs,
			nrows,
			ncols,
			row_chunk,
			col_chunk,
			lhs_rs,
			rhs_cs,
			packed_lhs_rs,
			packed_rhs_cs,
			row,
			col,
			pos,
			info,
		)
	}
}

/// [`kernel`] with an optional executor, optional job-table scratch, and optional per-domain
/// packing slabs: `fork = Some(f)` runs the parallel stages on `f` (and `n_threads` must be
/// `f.width()`), `None` runs them on spindle's pool. `scratch` supplies the job tables of the
/// parallel stages; without it (or when it is too short for this subproblem) they are allocated
/// for the call.
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_with(
	ov: GemmOverrides,
	n_threads: usize,
	fork: Option<&dyn Fork>,
	scratch: Option<&mut MilliScratch<'_>>,
	domain_slabs: Option<DomainPlan<'_>>,
	pack_lhs: bool,
	pack_rhs: bool,
	microkernel: &[unsafe extern "C" fn()],
	pack: &[unsafe extern "C" fn()],

	mr: usize,
	nr: usize,
	sizeof: usize,

	lhs: *const (),
	packed_lhs: *mut (),

	rhs: *const (),
	packed_rhs: *mut (),

	nrows: usize,
	ncols: usize,

	row_chunk: &[usize],
	col_chunk: &[usize],
	lhs_rs: &[isize],
	rhs_cs: &[isize],
	packed_lhs_rs: &[isize],
	packed_rhs_cs: &[isize],

	row: usize,
	col: usize,

	pos: Position,
	info: &MicrokernelInfo,
) {
	let mut seq = Milli { mr, nr, sizeof };
	#[cfg(feature = "rayon")]
	let mut par;
	#[cfg(feature = "rayon")]
	let mut owned_tables: Option<Vec<AtomicU8>> = None;
	#[cfg(feature = "rayon")]
	let mut owned_gtids: Option<Vec<CachePaddedAtomicUsize>> = None;

	// SAFETY: Caller upholds the `kernel` safety contract; any `MilliScratch` subslices cast to
	// `AtomicU8` / `CachePaddedAtomicUsize` are checked for bounds and alignment and zero-filled
	// before forming the typed mutable references.
	unsafe {
		kernel_imp(
			#[cfg(feature = "rayon")]
			if n_threads > 1 {
				par = {
					let num_domains = domain_slabs.map_or(1, |s| s.slabs.len());
					// `gemm_team` keeps every domain's tables and counter in that domain's storage.
					let team = domain_slabs.is_some_and(|d| !d.slabs[0].header.is_null());
					let leaf_max_rows = row_chunk
						.iter()
						.take(row_chunk.len().saturating_sub(1))
						.copied()
						.fold(nrows, usize::min);
					let leaf_max_cols = col_chunk
						.iter()
						.take(col_chunk.len().saturating_sub(1))
						.copied()
						.fold(ncols, usize::min);
					let max_i = leaf_max_rows.div_ceil(mr);
					let max_j = leaf_max_cols.div_ceil(nr);
					let per_domain = max_i.saturating_add(max_j);
					let table_stride = if num_domains <= 1 {
						per_domain
					} else {
						per_domain.div_ceil(CACHE_LINE_BYTES) * CACHE_LINE_BYTES
					};
					let tables_bytes = if team { 0 } else { num_domains * table_stride };
					let need_extra_gtids = !team && num_domains > MAX_STACK_DOMAINS;
					let gtids_bytes = if need_extra_gtids { num_domains * CACHE_LINE_BYTES } else { 0 };

					let (pack_tables, extra_gtids): (&mut [AtomicU8], Option<&mut [CachePaddedAtomicUsize]>) = if team {
						(&mut [][..], None)
					} else if let Some(s) = scratch {
						let skip = if num_domains <= 1 {
							0
						} else {
							s.tables.as_mut_ptr().align_offset(CACHE_LINE_BYTES)
						};
						let total_bytes = tables_bytes.saturating_add(gtids_bytes);
						if skip <= s.tables.len() && s.tables.len() - skip >= total_bytes {
							let base = s.tables.as_mut_ptr().add(skip);
							// Zero-initialise the exact subslice we hand to `MilliPar`.
							core::ptr::write_bytes(base, 0, total_bytes);
							// SAFETY: `base` is valid for `tables_bytes` initialised zero bytes,
							// and `AtomicU8` has size 1, align 1, and valid all-zero
							// representation.
							let tables = core::slice::from_raw_parts_mut(base.cast::<AtomicU8>(), tables_bytes);
							let gtids = if need_extra_gtids {
								let gptr = base.add(tables_bytes);
								// SAFETY: `num_domains > 64 > 1`, so `base` is 64-byte aligned and
								// `tables_bytes` is a multiple of 64; `gptr` is 64-byte aligned,
								// valid for `num_domains * 64` initialised zero bytes, and
								// `CachePaddedAtomicUsize` is `#[repr(C, align(64))]` of size 64
								// with valid all-zero representation.
								Some(core::slice::from_raw_parts_mut(gptr.cast::<CachePaddedAtomicUsize>(), num_domains))
							} else {
								None
							};
							(tables, gtids)
						} else {
							let tables = owned_tables.insert((0..tables_bytes).map(|_| AtomicU8::new(0)).collect());
							let gtids = if need_extra_gtids {
								Some(
									owned_gtids
										.insert((0..num_domains).map(|_| CachePaddedAtomicUsize(AtomicUsize::new(0))).collect())
										.as_mut_slice(),
								)
							} else {
								None
							};
							(tables.as_mut_slice(), gtids)
						}
					} else {
						let tables = owned_tables.insert((0..tables_bytes).map(|_| AtomicU8::new(0)).collect());
						let gtids = if need_extra_gtids {
							Some(
								owned_gtids
									.insert((0..num_domains).map(|_| CachePaddedAtomicUsize(AtomicUsize::new(0))).collect())
									.as_mut_slice(),
							)
						} else {
							None
						};
						(tables.as_mut_slice(), gtids)
					};

					MilliPar {
						ov,
						#[cfg(feature = "bench-internals")]
						strip_claim: match strip_override() {
							StripOverride::All => StripClaim::ForceOn,
							StripOverride::First if info.flags & FLAGS_ACCUM == 0 => StripClaim::ForceOn,
							StripOverride::First => StripClaim::ForceOff,
							StripOverride::None => StripClaim::Default,
						},
						mr,
						nr,
						sizeof,
						hyper: 1,
						pack_tables,
						max_i,
						max_j,
						table_stride,
						extra_gtids,
						domains: domain_slabs,
						pack_lhs,
						pack_rhs,
						n_threads,
						fork,
					}
				};
				&mut par
			} else {
				&mut seq
			},
			#[cfg(not(feature = "rayon"))]
			&mut seq,
			microkernel,
			pack,
			mr,
			nr,
			lhs,
			packed_lhs,
			rhs,
			packed_rhs,
			nrows,
			ncols,
			row_chunk,
			col_chunk,
			lhs_rs,
			rhs_cs,
			packed_lhs_rs,
			packed_rhs_cs,
			row,
			col,
			pos,
			info,
		)
	};
}

#[cfg(test)]
mod tests_f64 {
	use core::ptr::null_mut;

	use super::*;

	use aligned_vec::*;
	use rand::prelude::*;

	#[test]
	fn test_avx512_microkernel() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let rng = &mut StdRng::seed_from_u64(0);

		let sizeof = size_of::<f64>() as isize;
		let len = 64 / size_of::<f64>();

		for pack_lhs in [false, true] {
			for pack_rhs in [false] {
				for alpha in [1.0, 0.0, 2.5] {
					let alpha: f64 = alpha;
					for m in 1..=48usize {
						for n in (1..=4usize).chain([5]) {
							for cs in [m.next_multiple_of(48)] {
								let acs = m.next_multiple_of(48);
								let k = 2usize;

								let packed_lhs: &mut [f64] = &mut avec![0.0; acs * k];
								let packed_rhs: &mut [f64] = &mut avec![0.0; n.next_multiple_of(4) * k];
								let lhs: &mut [f64] = &mut avec![0.0; cs * k];
								let rhs: &mut [f64] = &mut avec![0.0; n * k];
								let dst: &mut [f64] = &mut avec![0.0; cs * n];
								let target = &mut *avec![0.0; cs * n];

								rng.fill(lhs);
								rng.fill(rhs);

								for i in 0..m {
									for j in 0..n {
										let target = &mut target[i + cs * j];
										let mut acc = 0.0;
										for depth in 0..k {
											acc = f64::mul_add(lhs[i + cs * depth], rhs[depth + k * j], acc);
										}
										*target = f64::mul_add(acc, alpha, *target);
									}
								}

								unsafe {
									millikernel_colmajor(
										F64_SIMD512x4[3],
										F64_SIMDpack_512[0],
										48,
										4,
										8,
										lhs.as_ptr() as _,
										if pack_lhs { packed_lhs.as_mut_ptr() as _ } else { lhs.as_ptr() as _ },
										rhs.as_ptr() as _,
										if pack_rhs { packed_rhs.as_mut_ptr() as _ } else { rhs.as_ptr() as _ },
										m,
										n,
										&MillikernelInfo {
											lhs_rs: 48 * sizeof,
											packed_lhs_rs: if pack_lhs { 48 * sizeof * k as isize } else { 48 * sizeof },
											rhs_cs: 4 * sizeof * k as isize,
											packed_rhs_cs: 4 * sizeof * k as isize,
											micro: MicrokernelInfo {
												flags: 0,
												depth: k,
												lhs_rs: sizeof,
												lhs_cs: cs as isize * sizeof,
												rhs_rs: sizeof,
												rhs_cs: k as isize * sizeof,
												alpha: &raw const alpha as _,
												ptr: dst.as_mut_ptr() as _,
												rs: sizeof,
												cs: cs as isize * sizeof,
												row_idx: null_mut(),
												col_idx: null_mut(),
												diag_ptr: null(),
												diag_stride: 0,
											},
										},
										&mut Position { row: 0, col: 0 },
									)
								};
								assert_eq!(dst, target);
							}
						}
					}
				}
			}
		}
	}

	#[test]
	fn test_gemm() {
		let rng = &mut StdRng::seed_from_u64(0);

		let sizeof = size_of::<f64>() as isize;
		let len = 64 / size_of::<f64>();

		for instr in [InstrSet::Avx256, InstrSet::Avx512] {
			if matches!(instr, InstrSet::Avx512) && !crate::has_avx512() {
				continue;
			}
			for pack_lhs in [false, true] {
				for pack_rhs in [false] {
					for alpha in [1.0, 0.0, 2.5] {
						let alpha: f64 = alpha;
						for m in (1..=48usize).chain([513]) {
							for n in (1..=4usize).chain([512]) {
								for cs in [m.next_multiple_of(48)] {
									let acs = m.next_multiple_of(48);
									let k = 513usize;

									let packed_lhs: &mut [f64] = &mut avec![0.0; acs * k];
									let packed_rhs: &mut [f64] = &mut avec![0.0; n.next_multiple_of(4) * k];
									let lhs: &mut [f64] = &mut avec![0.0; cs * k];
									let rhs: &mut [f64] = &mut avec![0.0; n * k];
									let dst: &mut [f64] = &mut avec![0.0; cs * n];
									let target = &mut *avec![0.0; cs * n];

									rng.fill(lhs);
									rng.fill(rhs);

									for i in 0..m {
										for j in 0..n {
											let target = &mut target[i + cs * j];
											let mut acc = 0.0;
											for depth in 0..k {
												acc = f64::mul_add(lhs[i + cs * depth], rhs[depth + k * j], acc);
											}
											*target = f64::mul_add(acc, alpha, *target);
										}
									}

									unsafe {
										gemm(
											DType::F64,
											IType::U64,
											instr,
											m,
											n,
											k,
											dst.as_mut_ptr() as _,
											1,
											cs as isize,
											null(),
											null(),
											DstKind::Full,
											Accum::Add,
											lhs.as_ptr() as _,
											1,
											cs as isize,
											false,
											null(),
											0,
											rhs.as_ptr() as _,
											1,
											k as isize,
											false,
											&raw const alpha as _,
											1,
										)
									};
									for (i, (&target, &dst)) in core::iter::zip(&*target, &*dst).enumerate() {
										if (target - dst).abs().partial_cmp(&1e-6) != Some(core::cmp::Ordering::Less) {
											dbg!(i / cs, i % cs, target, dst);
											panic!();
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
	#[test]
	fn test_avx512_kernel() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let m = 1023usize;
		let n = 1023usize;
		let k = 5usize;

		let rng = &mut StdRng::seed_from_u64(0);
		let sizeof = size_of::<f64>() as isize;
		let cs = m.next_multiple_of(8);
		let cs = Ord::max(4096, cs);

		let lhs: &mut [f64] = &mut avec![0.0; cs * k];
		let rhs: &mut [f64] = &mut avec![0.0; k * n];
		let target: &mut [f64] = &mut avec![0.0; cs * n];

		rng.fill(lhs);
		rng.fill(rhs);

		unsafe {
			gemm::gemm(
				m,
				n,
				k,
				target.as_mut_ptr(),
				cs as isize,
				1,
				true,
				lhs.as_ptr(),
				cs as isize,
				1,
				rhs.as_ptr(),
				k as isize,
				1,
				1.0,
				1.0,
				false,
				false,
				false,
				gemm::Parallelism::None,
			);
		}

		for pack_lhs in [false, true] {
			for pack_rhs in [false] {
				let dst = &mut *avec![0.0; cs * n];
				let packed_lhs = &mut *avec![0.0f64; m.next_multiple_of(8) * k];
				let packed_rhs = &mut *avec![0.0; if pack_rhs { n.next_multiple_of(4) * k } else { 0 }];

				unsafe {
					let row_chunk = [48 * 32, 48 * 16, 48];
					let col_chunk = [48 * 64, 48 * 32, 48, 4];

					let lhs_rs = row_chunk.map(|m| m as isize * sizeof);
					let rhs_cs = col_chunk.map(|n| (n * k) as isize * sizeof);
					let packed_lhs_rs = row_chunk.map(|m| (m * k) as isize * sizeof);
					let packed_rhs_cs = col_chunk.map(|n| (n * k) as isize * sizeof);

					kernel(
						1,
						&F64_SIMD512x4[..24],
						&F64_SIMDpack_512,
						48,
						4,
						size_of::<f64>(),
						lhs.as_ptr() as _,
						if pack_lhs { packed_lhs.as_mut_ptr() as _ } else { lhs.as_ptr() as _ },
						rhs.as_ptr() as _,
						if pack_rhs { packed_rhs.as_mut_ptr() as _ } else { rhs.as_ptr() as _ },
						m,
						n,
						&row_chunk,
						&col_chunk,
						&lhs_rs,
						&rhs_cs,
						&if pack_lhs { packed_lhs_rs } else { lhs_rs },
						&if pack_rhs { packed_rhs_cs } else { rhs_cs },
						0,
						0,
						Position { row: 0, col: 0 },
						&MicrokernelInfo {
							flags: 0,
							depth: k,
							lhs_rs: sizeof,
							lhs_cs: cs as isize * sizeof,
							rhs_rs: sizeof,
							rhs_cs: k as isize * sizeof,
							alpha: &1.0f64 as *const _ as _,
							ptr: dst.as_mut_ptr() as _,
							rs: sizeof,
							cs: cs as isize * sizeof,
							row_idx: null_mut(),
							col_idx: null_mut(),
							diag_ptr: null(),
							diag_stride: 0,
						},
					);
				}
				for (i, (&target, &dst)) in core::iter::zip(&*target, &*dst).enumerate() {
					if (target - dst).abs().partial_cmp(&1e-6) != Some(core::cmp::Ordering::Less) {
						dbg!(i / cs, i % cs, target, dst);
						panic!();
					}
				}
			}
		}
	}
}

#[cfg(test)]
mod tests_c64 {
	use super::*;

	use aligned_vec::*;
	use bytemuck::*;
	use core::ptr::null_mut;
	use gemm::c64;
	use rand::prelude::*;

	#[test]
	fn test_avx512_microkernel() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let rng = &mut StdRng::seed_from_u64(0);

		let sizeof = size_of::<c64>() as isize;
		let len = 64 / size_of::<c64>();

		for pack_lhs in [false, true] {
			for pack_rhs in [false] {
				for alpha in [1.0.into(), 0.0.into(), c64::new(0.0, 3.5), c64::new(2.5, 3.5)] {
					let alpha: c64 = alpha;
					for m in 1..=24usize {
						for n in (1..=4usize).into_iter().chain([8]) {
							for cs in [m.next_multiple_of(len), m] {
								for conj_lhs in [false, true] {
									for conj_rhs in [false, true] {
										let conj_different = conj_lhs != conj_rhs;

										let acs = m.next_multiple_of(len);
										let k = 1usize;

										let packed_lhs: &mut [c64] = &mut avec![0.0.into(); acs * k];
										let packed_rhs: &mut [c64] = &mut avec![0.0.into(); n.next_multiple_of(4) * k];
										let lhs: &mut [c64] = &mut avec![0.0.into(); cs * k];
										let rhs: &mut [c64] = &mut avec![0.0.into(); n * k];
										let dst: &mut [c64] = &mut avec![0.0.into(); cs * n];
										let target: &mut [c64] = &mut avec![0.0.into(); cs * n];

										rng.fill(cast_slice_mut::<c64, f64>(lhs));
										rng.fill(cast_slice_mut::<c64, f64>(rhs));

										for i in 0..m {
											for j in 0..n {
												let target = &mut target[i + cs * j];
												let mut acc: c64 = 0.0.into();
												for depth in 0..k {
													let mut l = lhs[i + cs * depth];
													let mut r = rhs[depth + k * j];
													if conj_lhs {
														l = l.conj();
													}
													if conj_rhs {
														r = r.conj();
													}

													acc = l * r + acc;
												}
												*target = acc * alpha + *target;
											}
										}

										unsafe {
											millikernel_colmajor(
												C64_SIMD512x4[3],
												C64_SIMDpack_512[0],
												24,
												4,
												16,
												lhs.as_ptr() as _,
												if pack_lhs { packed_lhs.as_mut_ptr() as _ } else { lhs.as_ptr() as _ },
												rhs.as_ptr() as _,
												if pack_rhs { packed_rhs.as_mut_ptr() as _ } else { rhs.as_ptr() as _ },
												m,
												n,
												&MillikernelInfo {
													lhs_rs: 24 * sizeof,
													packed_lhs_rs: 24 * sizeof * k as isize,
													rhs_cs: 4 * sizeof * k as isize,
													packed_rhs_cs: 4 * sizeof * k as isize,
													micro: MicrokernelInfo {
														flags: ((conj_lhs as usize) << 1) | ((conj_different as usize) << 2),
														depth: k,
														lhs_rs: sizeof,
														lhs_cs: cs as isize * sizeof,
														rhs_rs: sizeof,
														rhs_cs: k as isize * sizeof,
														alpha: &raw const alpha as _,
														ptr: dst.as_mut_ptr() as _,
														rs: sizeof,
														cs: cs as isize * sizeof,
														row_idx: null_mut(),
														col_idx: null_mut(),
														diag_ptr: null(),
														diag_stride: 0,
													},
												},
												&mut Position { row: 0, col: 0 },
											)
										};
										for (i, (&target, &dst)) in core::iter::zip(&*target, &*dst).enumerate() {
											if (target - dst).norm_sqr().sqrt().partial_cmp(&1e-6) != Some(core::cmp::Ordering::Less) {
												dbg!(i / cs, i % cs, target, dst);
												panic!();
											}
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
}

#[cfg(test)]
mod tests_f32 {
	use core::ptr::null_mut;

	use super::*;

	use aligned_vec::*;
	use rand::prelude::*;

	#[test]
	fn test_avx512_microkernel() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let rng = &mut StdRng::seed_from_u64(0);

		let sizeof = size_of::<f32>() as isize;
		let len = 64 / size_of::<f32>();

		for pack_lhs in [false, true] {
			for pack_rhs in [false] {
				for alpha in [1.0, 0.0, 2.5] {
					let alpha: f32 = alpha;
					for m in 1..=96usize {
						for n in (1..=4usize).into_iter().chain([8]) {
							for cs in [m.next_multiple_of(len), m] {
								let acs = m.next_multiple_of(len);
								let k = 1usize;

								let packed_lhs: &mut [f32] = &mut avec![0.0; acs * k];
								let packed_rhs: &mut [f32] = &mut avec![0.0; n.next_multiple_of(4) * k];
								let lhs: &mut [f32] = &mut avec![0.0; cs * k];
								let rhs: &mut [f32] = &mut avec![0.0; n * k];
								let dst: &mut [f32] = &mut avec![0.0; cs * n];
								let target = &mut *avec![0.0; cs * n];

								rng.fill(lhs);
								rng.fill(rhs);

								for i in 0..m {
									for j in 0..n {
										let target = &mut target[i + cs * j];
										let mut acc = 0.0;
										for depth in 0..k {
											acc = f32::mul_add(lhs[i + cs * depth], rhs[depth + k * j], acc);
										}
										*target = f32::mul_add(acc, alpha, *target);
									}
								}

								unsafe {
									millikernel_rowmajor(
										F32_SIMD512x4[3],
										F32_SIMDpack_512[0],
										96,
										4,
										4,
										lhs.as_ptr() as _,
										if pack_lhs { packed_lhs.as_mut_ptr() as _ } else { lhs.as_ptr() as _ },
										rhs.as_ptr() as _,
										if pack_rhs { packed_rhs.as_mut_ptr() as _ } else { rhs.as_ptr() as _ },
										m,
										n,
										&MillikernelInfo {
											lhs_rs: 96 * sizeof,
											packed_lhs_rs: 96 * sizeof * k as isize,
											rhs_cs: 4 * sizeof * k as isize,
											packed_rhs_cs: 4 * sizeof * k as isize,
											micro: MicrokernelInfo {
												flags: (1 << 63),
												depth: k,
												lhs_rs: sizeof,
												lhs_cs: cs as isize * sizeof,
												rhs_rs: sizeof,
												rhs_cs: k as isize * sizeof,
												alpha: &raw const alpha as _,
												ptr: dst.as_mut_ptr() as _,
												rs: sizeof,
												cs: cs as isize * sizeof,
												row_idx: null_mut(),
												col_idx: null_mut(),
												diag_ptr: null(),
												diag_stride: 0,
											},
										},
										&mut Position { row: 0, col: 0 },
									)
								};
								assert_eq!(dst, target);
							}
						}
					}
				}
			}
		}
	}

	#[test]
	fn test_avx512_kernel() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let m = 6000usize;
		let n = 2000usize;
		let k = 5usize;

		let rng = &mut StdRng::seed_from_u64(0);
		let sizeof = size_of::<f32>() as isize;
		let cs = m.next_multiple_of(16);
		let cs = Ord::max(4096, cs);

		let lhs: &mut [f32] = &mut avec![0.0; cs * k];
		let rhs: &mut [f32] = &mut avec![0.0; k * n];
		let target: &mut [f32] = &mut avec![0.0; cs * n];

		rng.fill(lhs);
		rng.fill(rhs);

		unsafe {
			gemm::gemm(
				m,
				n,
				k,
				target.as_mut_ptr(),
				cs as isize,
				1,
				true,
				lhs.as_ptr(),
				cs as isize,
				1,
				rhs.as_ptr(),
				k as isize,
				1,
				1.0,
				1.0,
				false,
				false,
				false,
				gemm::Parallelism::None,
			);
		}

		for pack_lhs in [false, true] {
			for pack_rhs in [false] {
				let dst = &mut *avec![0.0; cs * n];
				let packed_lhs = &mut *avec![0.0f32; m.next_multiple_of(16) * k];
				let packed_rhs = &mut *avec![0.0; if pack_rhs { n.next_multiple_of(4) * k } else { 0 }];

				unsafe {
					let row_chunk = [96 * 32, 96 * 16, 96 * 4, 96];
					let col_chunk = [1024, 256, 64, 16, 4];

					let lhs_rs = row_chunk.map(|m| m as isize * sizeof);
					let rhs_cs = col_chunk.map(|n| (n * k) as isize * sizeof);
					let packed_lhs_rs = row_chunk.map(|m| (m * k) as isize * sizeof);
					let mut packed_rhs_cs = col_chunk.map(|n| (n * k) as isize * sizeof);
					packed_rhs_cs[0] = 0;

					kernel(
						1,
						&F32_SIMD512x4[..24],
						&F32_SIMDpack_512,
						96,
						4,
						size_of::<f32>(),
						lhs.as_ptr() as _,
						if pack_lhs { packed_lhs.as_mut_ptr() as _ } else { lhs.as_ptr() as _ },
						rhs.as_ptr() as _,
						if pack_rhs { packed_rhs.as_mut_ptr() as _ } else { rhs.as_ptr() as _ },
						m,
						n,
						&row_chunk,
						&col_chunk,
						&lhs_rs,
						&rhs_cs,
						&if pack_lhs { packed_lhs_rs } else { lhs_rs },
						&if pack_rhs { packed_rhs_cs } else { rhs_cs },
						0,
						0,
						Position { row: 0, col: 0 },
						&MicrokernelInfo {
							flags: 0,
							depth: k,
							lhs_rs: sizeof,
							lhs_cs: cs as isize * sizeof,
							rhs_rs: sizeof,
							rhs_cs: k as isize * sizeof,
							alpha: &1.0f32 as *const _ as _,
							ptr: dst.as_mut_ptr() as _,
							rs: sizeof,
							cs: cs as isize * sizeof,
							row_idx: null_mut(),
							col_idx: null_mut(),
							diag_ptr: null(),
							diag_stride: 0,
						},
					)
				}
				for (i, (&target, &dst)) in core::iter::zip(&*target, &*dst).enumerate() {
					if (target - dst).abs().partial_cmp(&1e-6) != Some(core::cmp::Ordering::Less) {
						dbg!(i / cs, i % cs, target, dst);
						panic!();
					}
				}
			}
		}
	}
}

#[cfg(test)]
mod tests_c32 {
	use super::*;

	use aligned_vec::*;
	use bytemuck::*;
	use core::ptr::null_mut;
	use gemm::c32;
	use rand::prelude::*;

	#[test]
	fn test_avx512_microkernel() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let rng = &mut StdRng::seed_from_u64(0);

		let sizeof = size_of::<c32>() as isize;
		let len = 64 / size_of::<c32>();

		for pack_lhs in [false, true] {
			for pack_rhs in [false] {
				for alpha in [1.0.into(), 0.0.into(), c32::new(0.0, 3.5), c32::new(2.5, 3.5)] {
					let alpha: c32 = alpha;
					for m in 1..=127usize {
						for n in (1..=4usize).into_iter().chain([8]) {
							for cs in [m.next_multiple_of(len), m] {
								for conj_lhs in [false, true] {
									for conj_rhs in [false, true] {
										for diag_scale in [false, true] {
											if diag_scale && !pack_lhs {
												continue;
											}
											let conj_different = conj_lhs != conj_rhs;

											let acs = m.next_multiple_of(len);
											let k = 1usize;

											let packed_lhs: &mut [c32] = &mut avec![0.0.into(); acs * k];
											let packed_rhs: &mut [c32] = &mut avec![0.0.into(); n.next_multiple_of(4) * k];
											let lhs: &mut [c32] = &mut avec![0.0.into(); cs * k];
											let rhs: &mut [c32] = &mut avec![0.0.into(); n * k];
											let dst: &mut [c32] = &mut avec![0.0.into(); cs * n];
											let target: &mut [c32] = &mut avec![0.0.into(); cs * n];

											let diag: &mut [f32] = &mut avec![0.0; k];

											rng.fill(cast_slice_mut::<c32, f32>(lhs));
											rng.fill(cast_slice_mut::<c32, f32>(rhs));
											rng.fill(diag);

											for i in 0..m {
												for j in 0..n {
													let target = &mut target[i + cs * j];
													let mut acc: c32 = 0.0.into();
													for depth in 0..k {
														let mut l = lhs[i + cs * depth];
														let mut r = rhs[depth + k * j];
														let d = diag[depth];

														if conj_lhs {
															l = l.conj();
														}
														if conj_rhs {
															r = r.conj();
														}

														if diag_scale {
															acc += d * l * r;
														} else {
															acc += l * r;
														}
													}
													*target = acc * alpha + *target;
												}
											}

											unsafe {
												millikernel_colmajor(
													C32_SIMD512x4[3],
													C32_SIMDpack_512[0],
													48,
													4,
													8,
													lhs.as_ptr() as _,
													if pack_lhs { packed_lhs.as_mut_ptr() as _ } else { lhs.as_ptr() as _ },
													rhs.as_ptr() as _,
													if pack_rhs { packed_rhs.as_mut_ptr() as _ } else { rhs.as_ptr() as _ },
													m,
													n,
													&MillikernelInfo {
														lhs_rs: 48 * sizeof,
														packed_lhs_rs: 48 * sizeof * k as isize,
														rhs_cs: 4 * sizeof * k as isize,
														packed_rhs_cs: 4 * sizeof * k as isize,
														micro: MicrokernelInfo {
															flags: ((conj_lhs as usize) << 1) | ((conj_different as usize) << 2),
															depth: k,
															lhs_rs: sizeof,
															lhs_cs: cs as isize * sizeof,
															rhs_rs: sizeof,
															rhs_cs: k as isize * sizeof,
															alpha: &raw const alpha as _,
															ptr: dst.as_mut_ptr() as _,
															rs: sizeof,
															cs: cs as isize * sizeof,
															row_idx: null_mut(),
															col_idx: null_mut(),
															diag_ptr: if diag_scale { diag.as_ptr() as *const () } else { null() },
															diag_stride: if diag_scale { size_of::<f32>() as isize } else { 0 },
														},
													},
													&mut Position { row: 0, col: 0 },
												)
											};
											for (i, (&target, &dst)) in core::iter::zip(&*target, &*dst).enumerate() {
												if (target - dst).norm_sqr().sqrt().partial_cmp(&1e-4) != Some(core::cmp::Ordering::Less) {
													dbg!(i / cs, i % cs, target, dst);
													panic!();
												}
											}
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
}

#[cfg(test)]
mod tests_c32_lower {
	use super::*;

	use aligned_vec::*;
	use bytemuck::*;
	use core::ptr::null_mut;
	use gemm::c32;
	use rand::prelude::*;

	#[test]
	fn test_avx512_microkernel() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let rng = &mut StdRng::seed_from_u64(0);

		let sizeof = size_of::<c32>() as isize;
		let len = 64 / size_of::<c32>();

		for pack_lhs in [false, true] {
			for pack_rhs in [false] {
				for alpha in [1.0.into(), 0.0.into(), c32::new(0.0, 3.5), c32::new(2.5, 3.5)] {
					let alpha: c32 = alpha;
					for m in 1..=127usize {
						for n in (1..=4usize).chain([8, 32]) {
							for cs in [m, m.next_multiple_of(len)] {
								for conj_lhs in [false, true] {
									for conj_rhs in [false, true] {
										for diag_scale in [false, true] {
											if diag_scale && !pack_lhs {
												continue;
											}
											let conj_different = conj_lhs != conj_rhs;

											let acs = m.next_multiple_of(len);
											let k = 1usize;

											let packed_lhs: &mut [c32] = &mut avec![0.0.into(); acs * k];
											let packed_rhs: &mut [c32] = &mut avec![0.0.into(); n.next_multiple_of(4) * k];
											let lhs: &mut [c32] = &mut avec![0.0.into(); cs * k];
											let rhs: &mut [c32] = &mut avec![0.0.into(); n * k];
											let dst: &mut [c32] = &mut avec![0.0.into(); cs * n];
											let target: &mut [c32] = &mut avec![0.0.into(); cs * n];

											let diag: &mut [f32] = &mut avec![0.0; k];

											rng.fill(cast_slice_mut::<c32, f32>(lhs));
											rng.fill(cast_slice_mut::<c32, f32>(rhs));
											rng.fill(diag);

											for i in 0..m {
												for j in 0..n {
													if i < j {
														continue;
													}
													let target = &mut target[i + cs * j];
													let mut acc: c32 = 0.0.into();
													for depth in 0..k {
														let mut l = lhs[i + cs * depth];
														let mut r = rhs[depth + k * j];
														let d = diag[depth];

														if conj_lhs {
															l = l.conj();
														}
														if conj_rhs {
															r = r.conj();
														}

														if diag_scale {
															acc += d * l * r;
														} else {
															acc += l * r;
														}
													}
													*target = acc * alpha + *target;
												}
											}

											unsafe {
												millikernel_colmajor(
													C32_SIMD512x4[3],
													C32_SIMDpack_512[0],
													48,
													4,
													8,
													lhs.as_ptr() as _,
													if pack_lhs { packed_lhs.as_mut_ptr() as _ } else { lhs.as_ptr() as _ },
													rhs.as_ptr() as _,
													if pack_rhs { packed_rhs.as_mut_ptr() as _ } else { rhs.as_ptr() as _ },
													m,
													n,
													&MillikernelInfo {
														lhs_rs: 48 * sizeof,
														packed_lhs_rs: 48 * sizeof * k as isize,
														rhs_cs: 4 * sizeof * k as isize,
														packed_rhs_cs: 4 * sizeof * k as isize,
														micro: MicrokernelInfo {
															flags: ((conj_lhs as usize) << 1) | ((conj_different as usize) << 2) | (1 << 3),
															depth: k,
															lhs_rs: sizeof,
															lhs_cs: cs as isize * sizeof,
															rhs_rs: sizeof,
															rhs_cs: k as isize * sizeof,
															alpha: &raw const alpha as _,
															ptr: dst.as_mut_ptr() as _,
															rs: sizeof,
															cs: cs as isize * sizeof,
															row_idx: null_mut(),
															col_idx: null_mut(),
															diag_ptr: if diag_scale { diag.as_ptr() as *const () } else { null() },
															diag_stride: if diag_scale { size_of::<f32>() as isize } else { 0 },
														},
													},
													&mut Position { row: 0, col: 0 },
												)
											};
											for (i, (&target, &dst)) in core::iter::zip(&*target, &*dst).enumerate() {
												if (target - dst).norm_sqr().sqrt().partial_cmp(&1e-4) != Some(core::cmp::Ordering::Less) {
													dbg!(i / cs, i % cs, target, dst);
													panic!();
												}
											}
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}

	#[test]
	fn test_avx256microkernel() {
		let rng = &mut StdRng::seed_from_u64(0);

		let sizeof = size_of::<c32>() as isize;
		let len = 64 / size_of::<c32>();

		for pack_lhs in [false, true] {
			for pack_rhs in [false] {
				for alpha in [1.0.into(), 0.0.into(), c32::new(0.0, 3.5), c32::new(2.5, 3.5)] {
					let alpha: c32 = alpha;
					for m in 1..=127usize {
						for n in (1..=4usize).chain([8, 32]) {
							for cs in [m, m.next_multiple_of(len)] {
								for conj_lhs in [false, true] {
									for conj_rhs in [false, true] {
										for diag_scale in [false, true] {
											if diag_scale && !pack_lhs {
												continue;
											}

											let conj_different = conj_lhs != conj_rhs;

											let acs = m.next_multiple_of(len);
											let k = 1usize;

											let packed_lhs: &mut [c32] = &mut avec![0.0.into(); acs * k];
											let packed_rhs: &mut [c32] = &mut avec![0.0.into(); n.next_multiple_of(4) * k];
											let lhs: &mut [c32] = &mut avec![0.0.into(); cs * k];
											let rhs: &mut [c32] = &mut avec![0.0.into(); n * k];
											let dst: &mut [c32] = &mut avec![0.0.into(); cs * n];
											let target: &mut [c32] = &mut avec![0.0.into(); cs * n];

											let diag: &mut [f32] = &mut avec![0.0; k];

											rng.fill(cast_slice_mut::<c32, f32>(lhs));
											rng.fill(cast_slice_mut::<c32, f32>(rhs));
											rng.fill(diag);

											for i in 0..m {
												for j in 0..n {
													if i < j {
														continue;
													}
													let target = &mut target[i + cs * j];
													let mut acc: c32 = 0.0.into();
													for depth in 0..k {
														let mut l = lhs[i + cs * depth];
														let mut r = rhs[depth + k * j];
														let d = diag[depth];

														if conj_lhs {
															l = l.conj();
														}
														if conj_rhs {
															r = r.conj();
														}

														if diag_scale {
															acc += d * l * r;
														} else {
															acc += l * r;
														}
													}
													*target = acc * alpha + *target;
												}
											}

											unsafe {
												millikernel_colmajor(
													C32_SIMD256[3],
													C32_SIMDpack_256[0],
													12,
													4,
													8,
													lhs.as_ptr() as _,
													if pack_lhs { packed_lhs.as_mut_ptr() as _ } else { lhs.as_ptr() as _ },
													rhs.as_ptr() as _,
													if pack_rhs { packed_rhs.as_mut_ptr() as _ } else { rhs.as_ptr() as _ },
													m,
													n,
													&MillikernelInfo {
														lhs_rs: 12 * sizeof,
														packed_lhs_rs: 12 * sizeof * k as isize,
														rhs_cs: 4 * sizeof * k as isize,
														packed_rhs_cs: 4 * sizeof * k as isize,
														micro: MicrokernelInfo {
															flags: ((conj_lhs as usize) << 1) | ((conj_different as usize) << 2) | (1 << 3),
															depth: k,
															lhs_rs: sizeof,
															lhs_cs: cs as isize * sizeof,
															rhs_rs: sizeof,
															rhs_cs: k as isize * sizeof,
															alpha: &raw const alpha as _,
															ptr: dst.as_mut_ptr() as _,
															rs: sizeof,
															cs: cs as isize * sizeof,
															row_idx: null_mut(),
															col_idx: null_mut(),
															diag_ptr: if diag_scale { diag.as_ptr() as *const () } else { null() },
															diag_stride: if diag_scale { size_of::<f32>() as isize } else { 0 },
														},
													},
													&mut Position { row: 0, col: 0 },
												)
											};
											for (i, (&target, &dst)) in core::iter::zip(&*target, &*dst).enumerate() {
												if (target - dst).norm_sqr().sqrt().partial_cmp(&1e-4) != Some(core::cmp::Ordering::Less) {
													dbg!(i / cs, i % cs, target, dst);
													panic!();
												}
											}
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
}

#[cfg(test)]
mod tests_c32_lower_add {
	use super::*;

	use aligned_vec::*;
	use bytemuck::*;
	use gemm::c64;
	use rand::prelude::*;

	#[test]
	fn test_avx512_microkernel_rowmajor() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let rng = &mut StdRng::seed_from_u64(0);

		let sizeof = size_of::<c64>() as isize;
		let len = 64 / size_of::<c64>();

		for alpha in [1.0.into(), 0.0.into(), c64::new(0.0, 3.5), c64::new(2.5, 3.5)] {
			let alpha: c64 = alpha;
			for m in 1..=127usize {
				for n in (1..=4usize).chain([8, 32, 1024]) {
					for cs in [m, m.next_multiple_of(len)] {
						for conj_lhs in [false, true] {
							for conj_rhs in [false, true] {
								for diag_scale in [true, false] {
									let conj_different = conj_lhs != conj_rhs;

									let acs = m.next_multiple_of(24);
									let k = 1usize;
									dbg!(m, n, k, diag_scale, conj_lhs, conj_rhs);

									let packed_lhs: &mut [c64] = &mut avec![0.0.into(); acs * k];
									let packed_rhs: &mut [c64] = &mut avec![0.0.into(); n.next_multiple_of(4) * k];
									let lhs: &mut [c64] = &mut avec![0.0.into(); m * k];
									let rhs: &mut [c64] = &mut avec![0.0.into(); n * k];
									let dst: &mut [c64] = &mut avec![0.0.into(); cs * n];
									rng.fill(cast_slice_mut::<c64, f64>(dst));

									let target0: &mut [c64] = &mut dst.to_vec();
									let target1: &mut [c64] = &mut dst.to_vec();

									let diag: &mut [c64] = &mut avec![0.0.into(); k];

									rng.fill(cast_slice_mut::<c64, f64>(lhs));
									rng.fill(cast_slice_mut::<c64, f64>(rhs));

									for x in &mut *diag {
										x.re = rng.random();
									}

									for i in 0..m {
										for j in 0..n {
											let target = &mut target0[i + cs * j];
											let mut acc: c64 = 0.0.into();
											for depth in 0..k {
												let mut l = lhs[i * k + depth];
												let mut r = rhs[depth + k * j];
												let d = diag[depth];

												if conj_lhs {
													l = l.conj();
												}
												if conj_rhs {
													r = r.conj();
												}

												if diag_scale {
													acc += d * l * r;
												} else {
													acc += l * r;
												}
											}
											*target = acc * alpha;
										}
									}

									unsafe {
										gemm(
											DType::C64,
											IType::U64,
											InstrSet::Avx512,
											m,
											n,
											k,
											dst.as_mut_ptr() as _,
											1,
											cs as isize,
											null(),
											null(),
											DstKind::Full,
											Accum::Replace,
											lhs.as_ptr() as _,
											k as isize,
											1,
											conj_lhs,
											if diag_scale { diag.as_ptr() as _ } else { null() },
											if diag_scale { 1 } else { 0 },
											rhs.as_ptr() as _,
											1,
											k as isize,
											conj_rhs,
											&raw const alpha as _,
											1,
										)
									};

									for (i, (&target, &dst)) in core::iter::zip(&*target0, &*dst).enumerate() {
										if (target - dst).norm_sqr().sqrt().partial_cmp(&1e-4) != Some(core::cmp::Ordering::Less) {
											dbg!(i / cs, i % cs, target, dst);
											panic!();
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}

	#[test]
	fn test_avx512_microkernel_colmajor() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let rng = &mut StdRng::seed_from_u64(0);

		let sizeof = size_of::<c64>() as isize;
		let len = 64 / size_of::<c64>();

		for alpha in [1.0.into(), 0.0.into(), c64::new(0.0, 3.5), c64::new(2.5, 3.5)] {
			let alpha: c64 = alpha;
			for m in [4005usize] {
				for n in [2usize] {
					for cs in [4008] {
						for conj_lhs in [false, true] {
							for conj_rhs in [false, true] {
								for diag_scale in [true, false] {
									let conj_different = conj_lhs != conj_rhs;

									let acs = m.next_multiple_of(24);
									let k = 4005usize;
									dbg!(m, n, k, diag_scale, conj_lhs, conj_rhs);

									let lhs: &mut [c64] = &mut avec![0.0.into(); cs * k];
									let rhs: &mut [c64] = &mut avec![0.0.into(); n * cs];
									let dst: &mut [c64] = &mut avec![0.0.into(); cs * n];
									rng.fill(cast_slice_mut::<c64, f64>(dst));

									let target0: &mut [c64] = &mut dst.to_vec();
									let target1: &mut [c64] = &mut dst.to_vec();

									let diag: &mut [c64] = &mut avec![0.0.into(); k];

									rng.fill(cast_slice_mut::<c64, f64>(lhs));
									rng.fill(cast_slice_mut::<c64, f64>(rhs));

									for x in &mut *diag {
										x.re = rng.random();
									}

									for i in 0..m {
										for j in 0..n {
											let target = &mut target0[i + cs * j];
											let mut acc: c64 = 0.0.into();
											for depth in 0..k {
												let mut l = lhs[i + cs * depth];
												let mut r = rhs[depth + cs * j];
												let d = diag[depth];

												if conj_lhs {
													l = l.conj();
												}
												if conj_rhs {
													r = r.conj();
												}

												if diag_scale {
													acc += d * l * r;
												} else {
													acc += l * r;
												}
											}
											*target = acc * alpha;
										}
									}

									unsafe {
										gemm(
											DType::C64,
											IType::U64,
											InstrSet::Avx512,
											m,
											n,
											k,
											dst.as_mut_ptr() as _,
											1,
											cs as isize,
											null(),
											null(),
											DstKind::Full,
											Accum::Replace,
											lhs.as_ptr() as _,
											1,
											cs as isize,
											conj_lhs,
											if diag_scale { diag.as_ptr() as _ } else { null() },
											if diag_scale { 1 } else { 0 },
											rhs.as_ptr() as _,
											1,
											cs as isize,
											conj_rhs,
											&raw const alpha as _,
											2,
										)
									};

									for (i, (&target, &dst)) in core::iter::zip(&*target0, &*dst).enumerate() {
										if (target - dst).norm_sqr().sqrt().partial_cmp(&1e-8) != Some(core::cmp::Ordering::Less) {
											dbg!(i / cs, i % cs, target, dst);
											panic!();
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
}

#[cfg(test)]
mod tests_c32_upper {
	use super::*;

	use aligned_vec::*;
	use bytemuck::*;
	use core::ptr::null_mut;
	use gemm::c32;
	use rand::prelude::*;

	#[test]
	fn test_avx512_microkernel() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let rng = &mut StdRng::seed_from_u64(0);

		let sizeof = size_of::<c32>() as isize;
		let len = 64 / size_of::<c32>();

		for pack_lhs in [false, true] {
			for pack_rhs in [false] {
				for alpha in [1.0.into(), 0.0.into(), c32::new(0.0, 3.5), c32::new(2.5, 3.5)] {
					let alpha: c32 = alpha;
					for m in 1..=127usize {
						for n in [8].into_iter().chain(1..=4usize).chain([8]) {
							for cs in [m, m.next_multiple_of(len)] {
								for conj_lhs in [false, true] {
									for conj_rhs in [false, true] {
										for diag_scale in [false, true] {
											if diag_scale && !pack_lhs {
												continue;
											}
											let conj_different = conj_lhs != conj_rhs;

											let acs = m.next_multiple_of(len);
											let k = 1usize;

											let packed_lhs: &mut [c32] = &mut avec![0.0.into(); acs * k];
											let packed_rhs: &mut [c32] = &mut avec![0.0.into(); n.next_multiple_of(4) * k];
											let lhs: &mut [c32] = &mut avec![0.0.into(); cs * k];
											let rhs: &mut [c32] = &mut avec![0.0.into(); n * k];
											let dst: &mut [c32] = &mut avec![0.0.into(); cs * n];
											let target: &mut [c32] = &mut avec![0.0.into(); cs * n];

											let diag: &mut [f32] = &mut avec![0.0; k];

											rng.fill(cast_slice_mut::<c32, f32>(lhs));
											rng.fill(cast_slice_mut::<c32, f32>(rhs));
											rng.fill(diag);

											for i in 0..m {
												for j in 0..n {
													if i > j {
														continue;
													}
													let target = &mut target[i + cs * j];
													let mut acc: c32 = 0.0.into();
													for depth in 0..k {
														let mut l = lhs[i + cs * depth];
														let mut r = rhs[depth + k * j];
														let d = diag[depth];

														if conj_lhs {
															l = l.conj();
														}
														if conj_rhs {
															r = r.conj();
														}

														if diag_scale {
															acc += d * l * r;
														} else {
															acc += l * r;
														}
													}
													*target = acc * alpha + *target;
												}
											}

											unsafe {
												millikernel_colmajor(
													C32_SIMD512x4[3],
													C32_SIMDpack_512[0],
													48,
													4,
													8,
													lhs.as_ptr() as _,
													if pack_lhs { packed_lhs.as_mut_ptr() as _ } else { lhs.as_ptr() as _ },
													rhs.as_ptr() as _,
													if pack_rhs { packed_rhs.as_mut_ptr() as _ } else { rhs.as_ptr() as _ },
													m,
													n,
													&MillikernelInfo {
														lhs_rs: 48 * sizeof,
														packed_lhs_rs: 48 * sizeof * k as isize,
														rhs_cs: 4 * sizeof * k as isize,
														packed_rhs_cs: 4 * sizeof * k as isize,
														micro: MicrokernelInfo {
															flags: ((conj_lhs as usize) << 1) | ((conj_different as usize) << 2) | (1 << 4),
															depth: k,
															lhs_rs: sizeof,
															lhs_cs: cs as isize * sizeof,
															rhs_rs: sizeof,
															rhs_cs: k as isize * sizeof,
															alpha: &raw const alpha as _,
															ptr: dst.as_mut_ptr() as _,
															rs: sizeof,
															cs: cs as isize * sizeof,
															row_idx: null_mut(),
															col_idx: null_mut(),
															diag_ptr: if diag_scale { diag.as_ptr() as *const () } else { null() },
															diag_stride: if diag_scale { size_of::<f32>() as isize } else { 0 },
														},
													},
													&mut Position { row: 0, col: 0 },
												)
											};
											for (i, (&target, &dst)) in core::iter::zip(&*target, &*dst).enumerate() {
												if (target - dst).norm_sqr().sqrt().partial_cmp(&1e-4) != Some(core::cmp::Ordering::Less) {
													dbg!(i / cs, i % cs, target, dst);
													panic!();
												}
											}
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
}

#[cfg(test)]
mod transpose_tests {
	use super::*;
	use aligned_vec::avec;
	use rand::prelude::*;

	#[test]
	fn test_b128() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let rng = &mut StdRng::seed_from_u64(0);

		for m in 1..=24 {
			let n = 127;

			let src = &mut *avec![0u128; m * n];
			let dst = &mut *avec![0u128; m.next_multiple_of(8) * n];

			rng.fill(src);
			rng.fill(dst);

			let ptr = C64_SIMDpack_512[(24 - m) / 4];
			let info = MicrokernelInfo {
				flags: 0,
				depth: n,
				lhs_rs: (n * size_of::<u128>()) as isize,
				lhs_cs: size_of::<u128>() as isize,
				rhs_rs: 0,
				rhs_cs: 0,
				alpha: null(),
				ptr: null_mut(),
				rs: 0,
				cs: 0,
				row_idx: null(),
				col_idx: null(),
				diag_ptr: null(),
				diag_stride: 0,
			};

			unsafe {
				call_kernel! {
					in("r10") ptr,
					in("rax") src.as_ptr(),
					in("r15") dst.as_mut_ptr(),
					in("r8") m,
					in("rsi") &info,
				};
			}

			for j in 0..n {
				for i in 0..m {
					assert_eq!(src[i * n + j], dst[i + m.next_multiple_of(4) * j]);
				}
			}
		}
	}

	#[test]
	fn test_b64() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let rng = &mut StdRng::seed_from_u64(0);

		for m in 1..=48 {
			let n = 127;

			let src = &mut *avec![0u64; m * n];
			let dst = &mut *avec![0u64; m.next_multiple_of(8) * n];

			rng.fill(src);
			rng.fill(dst);

			let ptr = F64_SIMDpack_512[(48 - m) / 8];
			let info = MicrokernelInfo {
				flags: 0,
				depth: n,
				lhs_rs: (n * size_of::<u64>()) as isize,
				lhs_cs: size_of::<u64>() as isize,
				rhs_rs: 0,
				rhs_cs: 0,
				alpha: null(),
				ptr: null_mut(),
				rs: 0,
				cs: 0,
				row_idx: null(),
				col_idx: null(),
				diag_ptr: null(),
				diag_stride: 0,
			};

			unsafe {
				call_kernel! {
					in("r10") ptr,
					in("rax") src.as_ptr(),
					in("r15") dst.as_mut_ptr(),
					in("r8") m,
					in("rsi") &info,
				};
			}

			for j in 0..n {
				for i in 0..m {
					assert_eq!(src[i * n + j], dst[i + m.next_multiple_of(8) * j]);
				}
			}
		}
	}

	#[test]
	fn test_b32() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let rng = &mut StdRng::seed_from_u64(0);

		for m in 1..=96 {
			let n = 127;

			let src = &mut *avec![0u32; m * n];
			let dst = &mut *avec![0u32; m.next_multiple_of(16) * n];

			rng.fill(src);
			rng.fill(dst);

			let ptr = F32_SIMDpack_512[(96 - m) / 16];
			let info = MicrokernelInfo {
				flags: 0,
				depth: n,
				lhs_rs: (n * size_of::<f32>()) as isize,
				lhs_cs: size_of::<f32>() as isize,
				rhs_rs: 0,
				rhs_cs: 0,
				alpha: null(),
				ptr: null_mut(),
				rs: 0,
				cs: 0,
				row_idx: null(),
				col_idx: null(),
				diag_ptr: null(),
				diag_stride: 0,
			};

			unsafe {
				call_kernel! {
					in("r10") ptr,
					in("rax") src.as_ptr(),
					in("r15") dst.as_mut_ptr(),
					in("r8") m,
					in("rsi") &info,
				};
			}

			for j in 0..n {
				for i in 0..m {
					assert_eq!(src[i * n + j], dst[i + m.next_multiple_of(16) * j]);
				}
			}
		}
	}
}

#[cfg(test)]
mod tests_c32_gather_scatter {
	use super::*;

	use aligned_vec::*;
	use bytemuck::*;
	use core::ptr::null_mut;
	use gemm::c32;
	use rand::prelude::*;

	#[test]
	fn test_avx512_microkernel() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let rng = &mut StdRng::seed_from_u64(0);

		let sizeof = size_of::<c32>() as isize;
		let len = 64 / size_of::<c32>();

		for pack_lhs in [false, true] {
			for pack_rhs in [false] {
				for alpha in [1.0.into(), 0.0.into(), c32::new(0.0, 3.5), c32::new(2.5, 3.5)] {
					let alpha: c32 = alpha;
					for m in 1..=127usize {
						for n in [8].into_iter().chain(1..=4usize).chain([8]) {
							for cs in [m, m.next_multiple_of(len)] {
								for conj_lhs in [false, true] {
									for conj_rhs in [false, true] {
										for diag_scale in [false, true] {
											if diag_scale && !pack_lhs {
												continue;
											}

											let m = 2usize;
											let cs = m;
											let conj_different = conj_lhs != conj_rhs;

											let acs = m.next_multiple_of(len);
											let k = 1usize;

											let packed_lhs: &mut [c32] = &mut avec![0.0.into(); acs * k];
											let packed_rhs: &mut [c32] = &mut avec![0.0.into(); n.next_multiple_of(4) * k];
											let lhs: &mut [c32] = &mut avec![0.0.into(); cs * k];
											let rhs: &mut [c32] = &mut avec![0.0.into(); n * k];
											let dst: &mut [c32] = &mut avec![0.0.into(); 2 * cs * n];
											let target: &mut [c32] = &mut avec![0.0.into(); 2 * cs * n];

											let diag: &mut [f32] = &mut avec![0.0; k];

											rng.fill(cast_slice_mut::<c32, f32>(lhs));
											rng.fill(cast_slice_mut::<c32, f32>(rhs));
											rng.fill(diag);

											for i in 0..m {
												for j in 0..n {
													if i > j {
														continue;
													}
													let target = &mut target[2 * (i + cs * j)];
													let mut acc: c32 = 0.0.into();
													for depth in 0..k {
														let mut l = lhs[i + cs * depth];
														let mut r = rhs[depth + k * j];
														let d = diag[depth];

														if conj_lhs {
															l = l.conj();
														}
														if conj_rhs {
															r = r.conj();
														}

														if diag_scale {
															acc += d * l * r;
														} else {
															acc += l * r;
														}
													}
													*target = acc * alpha + *target;
												}
											}

											unsafe {
												millikernel_colmajor(
													C32_SIMD512x4[3],
													C32_SIMDpack_512[0],
													48,
													4,
													8,
													lhs.as_ptr() as _,
													if pack_lhs { packed_lhs.as_mut_ptr() as _ } else { lhs.as_ptr() as _ },
													rhs.as_ptr() as _,
													if pack_rhs { packed_rhs.as_mut_ptr() as _ } else { rhs.as_ptr() as _ },
													m,
													n,
													&MillikernelInfo {
														lhs_rs: 48 * sizeof,
														packed_lhs_rs: 48 * sizeof * k as isize,
														rhs_cs: 4 * sizeof * k as isize,
														packed_rhs_cs: 4 * sizeof * k as isize,
														micro: MicrokernelInfo {
															flags: ((conj_lhs as usize) << 1) | ((conj_different as usize) << 2) | (1 << 4),
															depth: k,
															lhs_rs: sizeof,
															lhs_cs: cs as isize * sizeof,
															rhs_rs: sizeof,
															rhs_cs: k as isize * sizeof,
															alpha: &raw const alpha as _,
															ptr: dst.as_mut_ptr() as _,
															rs: 2 * sizeof,
															cs: 2 * cs as isize * sizeof,
															row_idx: null_mut(),
															col_idx: null_mut(),
															diag_ptr: if diag_scale { diag.as_ptr() as *const () } else { null() },
															diag_stride: if diag_scale { size_of::<f32>() as isize } else { 0 },
														},
													},
													&mut Position { row: 0, col: 0 },
												)
											};
											for (i, (&target, &dst)) in core::iter::zip(&*target, &*dst).enumerate() {
												if (target - dst).norm_sqr().sqrt().partial_cmp(&1e-4) != Some(core::cmp::Ordering::Less) {
													dbg!(i / cs, i % cs, target, dst);
													panic!();
												}
											}
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}

	#[test]
	fn test_avx512_microkernel2() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let rng = &mut StdRng::seed_from_u64(0);

		let sizeof = size_of::<c32>() as isize;
		let len = 64 / size_of::<c32>();

		for pack_lhs in [false, true] {
			for pack_rhs in [false] {
				for alpha in [1.0.into(), 0.0.into(), c32::new(0.0, 3.5), c32::new(2.5, 3.5)] {
					let alpha: c32 = alpha;
					for m in 1..=127usize {
						for n in [8].into_iter().chain(1..=4usize).chain([8]) {
							for cs in [m, m.next_multiple_of(len)] {
								for conj_lhs in [false, true] {
									for conj_rhs in [false, true] {
										for diag_scale in [false, true] {
											if diag_scale && !pack_lhs {
												continue;
											}
											let m = 2usize;
											let cs = m;
											let conj_different = conj_lhs != conj_rhs;
											let idx = (0..Ord::max(m, n)).map(|i| 2 * i as u32).collect::<Vec<_>>();

											let acs = m.next_multiple_of(len);
											let k = 1usize;

											let packed_lhs: &mut [c32] = &mut avec![0.0.into(); acs * k];
											let packed_rhs: &mut [c32] = &mut avec![0.0.into(); n.next_multiple_of(4) * k];
											let lhs: &mut [c32] = &mut avec![0.0.into(); cs * k];
											let rhs: &mut [c32] = &mut avec![0.0.into(); n * k];
											let dst: &mut [c32] = &mut avec![0.0.into(); 2 * cs * n];
											let target: &mut [c32] = &mut avec![0.0.into(); 2 * cs * n];

											let diag: &mut [f32] = &mut avec![0.0; k];

											rng.fill(cast_slice_mut::<c32, f32>(lhs));
											rng.fill(cast_slice_mut::<c32, f32>(rhs));
											rng.fill(diag);

											for i in 0..m {
												for j in 0..n {
													if i > j {
														continue;
													}
													let target = &mut target[2 * (i + cs * j)];
													let mut acc: c32 = 0.0.into();
													for depth in 0..k {
														let mut l = lhs[i + cs * depth];
														let mut r = rhs[depth + k * j];
														let d = diag[depth];

														if conj_lhs {
															l = l.conj();
														}
														if conj_rhs {
															r = r.conj();
														}

														if diag_scale {
															acc += d * l * r;
														} else {
															acc += l * r;
														}
													}
													*target = acc * alpha + *target;
												}
											}

											unsafe {
												millikernel_colmajor(
													C32_SIMD512x4[3],
													C32_SIMDpack_512[0],
													48,
													4,
													8,
													lhs.as_ptr() as _,
													if pack_lhs { packed_lhs.as_mut_ptr() as _ } else { lhs.as_ptr() as _ },
													rhs.as_ptr() as _,
													if pack_rhs { packed_rhs.as_mut_ptr() as _ } else { rhs.as_ptr() as _ },
													m,
													n,
													&MillikernelInfo {
														lhs_rs: 48 * sizeof,
														packed_lhs_rs: 48 * sizeof * k as isize,
														rhs_cs: 4 * sizeof * k as isize,
														packed_rhs_cs: 4 * sizeof * k as isize,
														micro: MicrokernelInfo {
															flags: ((conj_lhs as usize) << 1)
																| ((conj_different as usize) << 2)
																| (1 << 4)
																| (1 << 5),
															depth: k,
															lhs_rs: sizeof,
															lhs_cs: cs as isize * sizeof,
															rhs_rs: sizeof,
															rhs_cs: k as isize * sizeof,
															alpha: &raw const alpha as _,
															ptr: dst.as_mut_ptr() as _,
															rs: sizeof,
															cs: cs as isize * sizeof,
															row_idx: idx.as_ptr() as _,
															col_idx: idx.as_ptr() as _,
															diag_ptr: if diag_scale { diag.as_ptr() as *const () } else { null() },
															diag_stride: if diag_scale { size_of::<f32>() as isize } else { 0 },
														},
													},
													&mut Position { row: 0, col: 0 },
												)
											};
											for (i, (&target, &dst)) in core::iter::zip(&*target, &*dst).enumerate() {
												if (target - dst).norm_sqr().sqrt().partial_cmp(&1e-4) != Some(core::cmp::Ordering::Less) {
													dbg!(i / cs, i % cs, target, dst);
													panic!();
												}
											}
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}

	#[test]
	fn test_avx512_microkernel3() {
		if !crate::has_avx512() {
			eprintln!("skipping: AVX-512 is not available");
			return;
		}
		let rng = &mut StdRng::seed_from_u64(0);

		let sizeof = size_of::<c32>() as isize;
		let len = 64 / size_of::<c32>();

		for pack_lhs in [true] {
			for pack_rhs in [false] {
				for alpha in [1.0.into(), 0.0.into(), c32::new(0.0, 3.5), c32::new(2.5, 3.5)] {
					let alpha: c32 = alpha;
					for m in 1..=127usize {
						for n in [8].into_iter().chain(1..=4usize).chain([8]) {
							for cs in [m, m.next_multiple_of(len)] {
								for conj_lhs in [false, true] {
									for conj_rhs in [false, true] {
										for diag_scale in [false, true] {
											if diag_scale && !pack_lhs {
												continue;
											}
											let m = 2usize;
											let cs = m;
											let conj_different = conj_lhs != conj_rhs;
											let idx = (0..Ord::max(m, n)).map(|i| 2 * i as u32).collect::<Vec<_>>();

											let acs = m.next_multiple_of(len);
											let k = 1usize;

											let packed_lhs: &mut [c32] = &mut avec![0.0.into(); acs * k];
											let packed_rhs: &mut [c32] = &mut avec![0.0.into(); n.next_multiple_of(4) * k];
											let lhs: &mut [c32] = &mut avec![0.0.into(); 2 * cs * k];
											let rhs: &mut [c32] = &mut avec![0.0.into(); n * k];
											let dst: &mut [c32] = &mut avec![0.0.into(); 2 * cs * n];
											let target: &mut [c32] = &mut avec![0.0.into(); 2 * cs * n];

											let diag: &mut [f32] = &mut avec![0.0; k];

											rng.fill(cast_slice_mut::<c32, f32>(lhs));
											rng.fill(cast_slice_mut::<c32, f32>(rhs));
											rng.fill(diag);

											for i in 0..m {
												for j in 0..n {
													if i > j {
														continue;
													}
													let target = &mut target[2 * (i + cs * j)];
													let mut acc: c32 = 0.0.into();
													for depth in 0..k {
														let mut l = lhs[2 * (i + cs * depth)];
														let mut r = rhs[depth + k * j];
														let d = diag[depth];

														if conj_lhs {
															l = l.conj();
														}
														if conj_rhs {
															r = r.conj();
														}

														if diag_scale {
															acc += d * l * r;
														} else {
															acc += l * r;
														}
													}
													*target = acc * alpha + *target;
												}
											}

											unsafe {
												millikernel_colmajor(
													C32_SIMD512x4[3],
													C32_SIMDpack_512[0],
													48,
													4,
													8,
													lhs.as_ptr() as _,
													if pack_lhs { packed_lhs.as_mut_ptr() as _ } else { lhs.as_ptr() as _ },
													rhs.as_ptr() as _,
													if pack_rhs { packed_rhs.as_mut_ptr() as _ } else { rhs.as_ptr() as _ },
													m,
													n,
													&MillikernelInfo {
														lhs_rs: 48 * sizeof,
														packed_lhs_rs: 48 * sizeof * k as isize,
														rhs_cs: 4 * sizeof * k as isize,
														packed_rhs_cs: 4 * sizeof * k as isize,
														micro: MicrokernelInfo {
															flags: ((conj_lhs as usize) * FLAGS_CONJ_LHS)
																| ((conj_different as usize) * FLAGS_CONJ_NEQ)
																| FLAGS_UPPER
																| FLAGS_32BIT_IDX
																| FLAGS_CPLX,
															depth: k,
															lhs_rs: 2 * sizeof,
															lhs_cs: 2 * cs as isize * sizeof,
															rhs_rs: sizeof,
															rhs_cs: k as isize * sizeof,
															alpha: &raw const alpha as _,
															ptr: dst.as_mut_ptr() as _,
															rs: sizeof,
															cs: cs as isize * sizeof,
															row_idx: idx.as_ptr() as _,
															col_idx: idx.as_ptr() as _,
															diag_ptr: if diag_scale { diag.as_ptr() as *const () } else { null() },
															diag_stride: if diag_scale { size_of::<f32>() as isize } else { 0 },
														},
													},
													&mut Position { row: 0, col: 0 },
												)
											};
											for (i, (&target, &dst)) in core::iter::zip(&*target, &*dst).enumerate() {
												if (target - dst).norm_sqr().sqrt().partial_cmp(&1e-4) != Some(core::cmp::Ordering::Less) {
													dbg!(i / cs, i % cs, target, dst);
													panic!();
												}
											}
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
}

#[cfg(test)]
mod tests_numa_placement {
	use super::*;

	/// Stripe assignment is the sorted node list indexed round-robin from stripe 0, so it does
	/// not depend on the order in which the fork's members arrived or started.
	#[test]
	fn striped_home_choice_is_deterministic() {
		let nodes = [0u32, 1, 2, 3];
		assert_eq!(numa_stripe_node(0, &nodes), 0);
		assert_eq!(numa_stripe_node(1, &nodes), 1);
		assert_eq!(numa_stripe_node(3, &nodes), 3);
		assert_eq!(numa_stripe_node(4, &nodes), 0);
		assert_eq!(numa_stripe_node(5, &nodes), 1);
		// Two nodes: alternating 2 MiB stripes, and a one-node fork homes every stripe there.
		assert_eq!(numa_stripe_node(0, &[0, 1]), 0);
		assert_eq!(numa_stripe_node(1, &[0, 1]), 1);
		assert_eq!(numa_stripe_node(2, &[0, 1]), 0);
		for stripe in 0..8 {
			assert_eq!(numa_stripe_node(stripe, &[3]), 3);
		}
	}

	#[test]
	fn striped_home_choice_uses_sparse_node_ids() {
		let nodes = [2, 7, 64];
		assert_eq!(core::array::from_fn(|s| numa_stripe_node(s, &nodes)), [2, 7, 64, 2, 7, 64, 2]);
	}

	/// Node bits are collected in ascending id order regardless of the order members report them.
	#[test]
	fn collected_nodes_are_sorted_and_distinct() {
		let mask = mask_of(&[5, 0, 63, 64, 70, 5]);
		let mut out = [0u32; 8];
		let n = numa_collect_nodes(&mask, &mut out);
		assert_eq!(&out[..n], &[0, 5, 63, 64, 70]);
	}

	#[test]
	fn empty_mask_has_no_nodes() {
		let mask = [0u64; NUMA_MASK_WORDS];
		let mut out = [0u32; 4];
		assert_eq!(numa_collect_nodes(&mask, &mut out), 0);
	}

	fn mask_of(nodes: &[usize]) -> [u64; NUMA_MASK_WORDS] {
		let mut mask = [0u64; NUMA_MASK_WORDS];
		for node in nodes {
			mask[node / 64] |= 1 << (node % 64);
		}
		mask
	}

	/// The number of nodes decides, not their ids.
	#[test]
	fn a_buffer_placed_on_at_most_two_nodes_is_kept() {
		for nodes in [&[0][..], &[1023], &[0, 1], &[0, 2], &[63, 64]] {
			assert!(numa_keeps_placed(&mask_of(nodes)), "{nodes:?}");
		}
		for nodes in [&[0, 1, 2][..], &[0, 1, 2, 3], &[5, 64, 1023]] {
			assert!(!numa_keeps_placed(&mask_of(nodes)), "{nodes:?}");
		}
	}

	/// Linux `mbind` needs `maxnode >= highest_node + 2`; empirically `maxnode = 1` for node 0
	/// returned EINVAL and `maxnode = 2` succeeded.
	#[test]
	fn mbind_maxnode_accounts_for_kernel_off_by_one() {
		assert_eq!(mbind_maxnode(0), 2);
		assert_eq!(mbind_maxnode(1), 3);
		assert_eq!(mbind_maxnode(3), 5);
	}

	#[test]
	fn plain_packing_buffer_is_page_sized_and_aligned() {
		let mut mem = AlignedMem::new();
		mem.ensure_pages(1);
		assert_eq!(mem.capacity(), 1);
		assert_eq!(mem.ptr as usize % NUMA_PAGE_BYTES, 0);
	}

	/// A fork of pinned threads: participant `j` runs on CPU `self.0[j]`.
	#[cfg(all(target_os = "linux", feature = "rayon"))]
	struct Pinned(Vec<usize>);

	#[cfg(all(target_os = "linux", feature = "rayon"))]
	impl Pinned {
		/// One participant on each CPU this process may use.
		fn on_all_cpus() -> Self {
			// SAFETY: `cpu_set_t` is plain bits, and the call gets its size.
			let all = unsafe {
				let mut all: libc::cpu_set_t = core::mem::zeroed();
				assert_eq!(libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut all), 0);
				all
			};
			// SAFETY: every `c` is below the size of the set.
			Self((0..libc::CPU_SETSIZE as usize).filter(|&c| unsafe { libc::CPU_ISSET(c, &all) }).collect())
		}

		/// The node of each participant.
		fn nodes(&self) -> Vec<u32> {
			let node_of: Vec<_> = self.0.iter().map(|_| core::sync::atomic::AtomicU32::new(0)).collect();
			self.run(&|j| node_of[j].store(linux_numa_current_node().expect("getcpu is refused"), core::sync::atomic::Ordering::Relaxed));
			node_of.into_iter().map(|n| n.into_inner()).collect()
		}
	}

	#[cfg(all(target_os = "linux", feature = "rayon"))]
	impl Fork for Pinned {
		fn width(&self) -> usize {
			self.0.len()
		}

		fn run(&self, f: &(dyn Fn(usize) + Sync)) {
			std::thread::scope(|s| {
				for (j, &cpu) in self.0.iter().enumerate() {
					s.spawn(move || {
						// SAFETY: `cpu_set_t` is plain bits, `cpu` came from such a set, and the
						// call gets its size.
						unsafe {
							let mut one: libc::cpu_set_t = core::mem::zeroed();
							libc::CPU_SET(cpu, &mut one);
							assert_eq!(libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &one), 0);
						}
						f(j)
					});
				}
			});
		}
	}

	/// Whether the buffer is bound, and on how many nodes it has pages, from the policy and the
	/// `N<node>=<pages>` fields of its line in `numa_maps`: the last one that starts at or before
	/// it.
	#[cfg(all(target_os = "linux", feature = "rayon"))]
	fn bound_and_homes(mem: &AlignedMem) -> (bool, usize) {
		let maps = std::fs::read_to_string("/proc/self/numa_maps").unwrap_or_default();
		let start = |l: &&str| usize::from_str_radix(l.split(' ').next().unwrap(), 16).unwrap();
		let line = maps.lines().take_while(|l| start(l) <= mem.ptr as usize).last().unwrap_or("");
		let homes = line.split(' ').filter(|f| f.starts_with('N') && f.contains('='));
		(line.contains(" bind"), homes.count())
	}

	/// Take the binding of the buffer away, so that a test sees whether it is asked for again.
	/// `false` where the host itself refuses `mbind`, as many containers do.
	#[cfg(all(target_os = "linux", feature = "rayon"))]
	fn unbind(mem: &AlignedMem) -> bool {
		let (policy, mask) = (libc::MPOL_DEFAULT as libc::c_ulong, core::ptr::null::<libc::c_ulong>());
		// SAFETY: the range is a live page-aligned mapping; MPOL_DEFAULT takes no node mask.
		let rc = unsafe { libc::syscall(libc::SYS_mbind, mem.ptr, mem.bytes, policy, mask, 0 as libc::c_ulong, 0 as libc::c_ulong) };
		if rc != 0 {
			println!("skipped: mbind is refused here ({})", std::io::Error::last_os_error());
		}
		rc == 0
	}

	/// Write to every stripe, as the members that pack do.
	#[cfg(all(target_os = "linux", feature = "rayon"))]
	fn touch(mem: &AlignedMem) {
		for stripe in 0..mem.bytes / NUMA_STRIPE_BYTES {
			// SAFETY: the stripe is inside the live mapping, and nothing else uses it.
			unsafe { mem.ptr.add(stripe * NUMA_STRIPE_BYTES).write_volatile(1) };
		}
	}

	/// The first byte: 1 after [`touch`], 0 in a new mapping.
	#[cfg(all(target_os = "linux", feature = "rayon"))]
	fn first_byte(mem: &AlignedMem) -> u8 {
		// SAFETY: the first byte of a live mapping, zero until it is written.
		unsafe { mem.ptr.read_volatile() }
	}

	/// The slab of a fork that spans several nodes is not homed on one of them. Another set of
	/// nodes gets a new buffer over its whole extent, also over a tail that the next product does
	/// not use; the same nodes keep the buffer and ask for no binding.
	#[cfg(all(target_os = "linux", feature = "rayon"))]
	#[test]
	fn placed_buffer_follows_the_nodes_of_the_fork() {
		let pages = 8 * NUMA_STRIPE_BYTES / NUMA_PAGE_BYTES;
		let all = Pinned::on_all_cpus();
		let node_of = all.nodes();
		let last = *node_of.iter().max().unwrap();
		let nodes = node_of.iter().collect::<std::collections::HashSet<_>>().len();
		if nodes == 1 {
			println!("skipped: the CPUs of this process are on one node");
			return;
		}
		let one = Pinned((0..all.width()).filter(|&j| node_of[j] == last).map(|j| all.0[j]).collect());

		let mut mem = AlignedMem::new();
		linux_numa_place(&mut mem, pages, &all);
		assert_eq!(bound_and_homes(&mem).1, nodes.min(8));
		if !unbind(&mem) {
			return;
		}
		for (fork, homes) in [(&one, 1), (&all, nodes.min(8))] {
			touch(&mem);
			// The first product on the other nodes is small, the second uses the old tail again.
			linux_numa_place(&mut mem, 1, fork);
			assert_eq!(first_byte(&mem), 0);
			linux_numa_place(&mut mem, pages, fork);
			// The fork on one node leaves the touch to its members. The binding sends the pages to
			// their node whichever thread touches them.
			if homes == 1 {
				touch(&mem);
			}
			assert_eq!(bound_and_homes(&mem), (true, homes));

			touch(&mem);
			assert!(unbind(&mem));
			linux_numa_place(&mut mem, pages / 2, fork);
			linux_numa_place(&mut mem, pages, fork);
			assert_eq!((first_byte(&mem), bound_and_homes(&mem).0), (1, false));
		}
	}

	/// The whole rounded capacity is bound at once, so growth inside it asks for nothing. Growth
	/// past it, or another set of nodes, gets a new buffer that is bound.
	#[cfg(all(target_os = "linux", feature = "rayon"))]
	#[test]
	fn placed_buffer_is_bound_again_only_when_it_is_new() {
		let (all, stripe) = (Pinned::on_all_cpus(), NUMA_STRIPE_BYTES / NUMA_PAGE_BYTES);
		let mut mem = AlignedMem::new();
		linux_numa_place(&mut mem, 3, &all);
		assert_eq!(mem.capacity(), stripe);
		touch(&mem);
		if !unbind(&mem) {
			return;
		}
		linux_numa_place(&mut mem, stripe, &all);
		assert_eq!((first_byte(&mem), bound_and_homes(&mem).0), (1, false));

		linux_numa_place(&mut mem, stripe + 1, &all);
		assert_eq!((mem.capacity(), first_byte(&mem), bound_and_homes(&mem).0), (2 * stripe, 0, true));

		// Pretend that the buffer was made for other nodes: a host with one node tests that too.
		touch(&mem);
		let mask = mem.mask;
		mem.mask[NUMA_MASK_WORDS - 1] ^= 1 << 63;
		assert!(unbind(&mem));
		linux_numa_place(&mut mem, 1, &all);
		assert_eq!((mem.capacity(), first_byte(&mem), bound_and_homes(&mem).0), (2 * stripe, 0, true));
		assert_eq!(mem.mask, mask);
	}

	/// Run `test` on `mem` in a thread where the system call `number` fails with `EPERM`, as in
	/// many containers. The filter lasts for the life of the thread, and the threads it starts
	/// inherit it.
	#[cfg(all(target_os = "linux", feature = "rayon"))]
	fn with_refused(number: libc::c_long, mem: &mut AlignedMem, test: fn(&mut AlignedMem)) {
		struct Lent<'a>(&'a mut AlignedMem);
		// SAFETY: a buffer is not tied to a thread, and the caller waits for the one that has it.
		unsafe impl Send for Lent<'_> {}
		let mem = Lent(mem);
		let run = move || {
			let mem = mem;
			let ret = (libc::BPF_RET | libc::BPF_K) as u16;
			// The first word a filter reads is the number of the system call.
			// SAFETY: the two functions only fill in a struct.
			let mut filter = unsafe {
				[
					libc::BPF_STMT((libc::BPF_LD | libc::BPF_W | libc::BPF_ABS) as u16, 0),
					libc::BPF_JUMP((libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K) as u16, number as u32, 0, 1),
					libc::BPF_STMT(ret, libc::SECCOMP_RET_ERRNO | libc::EPERM as u32),
					libc::BPF_STMT(ret, libc::SECCOMP_RET_ALLOW),
				]
			};
			let (len, filter) = (filter.len() as u16, filter.as_mut_ptr());
			let program = libc::sock_fprog { len, filter };
			let (on, off, mode): (libc::c_ulong, libc::c_ulong, _) = (1, 0, libc::SECCOMP_MODE_FILTER as libc::c_ulong);
			// SAFETY: `program` and the filter it points to outlive the call, which copies them.
			unsafe {
				assert_eq!(libc::prctl(libc::PR_SET_NO_NEW_PRIVS, on, off, off, off), 0);
				assert_eq!(libc::prctl(libc::PR_SET_SECCOMP, mode, &raw const program), 0);
			}
			test(mem.0)
		};
		std::thread::scope(|s| s.spawn(run).join().unwrap());
	}

	/// Where `mbind` is refused, a product still gets its buffer, spread by first touch alone, and
	/// later products keep it. The first one that may bind it does so, on the same buffer.
	#[cfg(all(target_os = "linux", feature = "rayon"))]
	#[test]
	fn refused_mbind_leaves_a_usable_buffer_and_is_tried_again() {
		const PAGES: usize = 8 * NUMA_STRIPE_BYTES / NUMA_PAGE_BYTES;
		let mut mem = AlignedMem::new();
		with_refused(libc::SYS_mbind, &mut mem, |mem| {
			let all = Pinned::on_all_cpus();
			linux_numa_place(mem, PAGES, &all);
			let nodes = numa_collect_nodes(&mem.mask, &mut [0u32; NUMA_MAX_NODES]);
			let (bound, homes) = bound_and_homes(mem);
			assert!(!bound);
			assert!(nodes == 1 || homes == nodes.min(8));
			for page in mem.as_pages_mut(PAGES) {
				page.write(Page([1; NUMA_PAGE_BYTES]));
			}
			linux_numa_place(mem, PAGES, &all);
			assert_eq!((first_byte(mem), bound_and_homes(mem).0), (1, false));
		});
		if !unbind(&mem) {
			return;
		}
		let all = Pinned::on_all_cpus();
		linux_numa_place(&mut mem, PAGES, &all);
		assert_eq!((first_byte(&mem), bound_and_homes(&mem).0), (1, true));
		assert!(unbind(&mem));
		linux_numa_place(&mut mem, PAGES, &all);
		assert_eq!((first_byte(&mem), bound_and_homes(&mem).0), (1, false));
	}

	/// Where no node is known, because `getcpu` is refused or no participant runs, a product gets
	/// an ordinary buffer. On a host with one node no placement is tried.
	#[cfg(all(target_os = "linux", feature = "rayon"))]
	#[test]
	fn unknown_nodes_leave_a_usable_buffer() {
		let mut mem = AlignedMem::new();
		with_refused(libc::SYS_getcpu, &mut mem, |mem| {
			place_packing_for_fork(mem, 3, Some(&Pinned::on_all_cpus()), 2);
		});
		assert!(mem.capacity() >= 3);
		let mut mem = AlignedMem::new();
		place_packing_for_fork(&mut mem, 3, Some(&Pinned(Vec::new())), 2);
		assert!(mem.capacity() >= 3);
	}

	/// A thread that alternates between products with and without a fork over one or two nodes maps
	/// one buffer, and one more when a product without a fork outgrows it. Over more nodes every
	/// fork maps one. A new mapping starts with zeros.
	#[cfg(all(target_os = "linux", feature = "rayon"))]
	#[test]
	fn products_without_a_fork_keep_a_buffer_placed_on_at_most_two_nodes() {
		let (all, stripe) = (Pinned::on_all_cpus(), NUMA_STRIPE_BYTES / NUMA_PAGE_BYTES);
		let node_of = all.nodes();
		let nodes: Vec<u32> = node_of.iter().copied().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
		for n in 1..=nodes.len() {
			let fork = Pinned((0..all.width()).filter(|&j| nodes[..n].contains(&node_of[j])).map(|j| all.0[j]).collect());
			let (mut mem, mut mappings) = (AlignedMem::new(), 0);
			for plain in [1, 0, stripe, 1, stripe + 1, 1, stripe + 1, 1] {
				linux_numa_place(&mut mem, 3, &fork);
				assert!(mem.mapping.is_some(), "the nodes of the CPUs are unknown: getcpu is refused");
				assert_eq!(mem.ptr as usize % NUMA_STRIPE_BYTES, 0);
				mappings += usize::from(first_byte(&mem) == 0);
				touch(&mem);
				place_packing_for_fork(&mut mem, plain, None, 1);
				assert!(mem.capacity() >= plain);
			}
			let expected = if n <= 2 { (2, 2 * stripe) } else { (8, 1) };
			assert_eq!((mappings, mem.capacity()), expected, "{n} nodes");
		}
	}

	/// Whatever nodes the host has: a product without a fork gives back a buffer placed on three,
	/// and gets an ordinary one of its own size.
	#[cfg(all(target_os = "linux", feature = "rayon"))]
	#[test]
	fn a_buffer_placed_on_three_nodes_is_given_back() {
		for plain in [0, 1, 5] {
			let mut mem = AlignedMem::new();
			mem.map_numa_aligned(3);
			mem.mask = mask_of(&[0, 1, 2]);
			place_packing_for_fork(&mut mem, plain, None, 1);
			assert!(mem.mapping.is_none());
			assert_eq!(mem.capacity(), plain);
		}
	}
}

#[cfg(test)]
mod tests_claim_pack {
	use super::*;
	use std::sync::atomic::AtomicUsize;

	/// Jobs that start together: exactly one of them packs, the others see 2 only after the
	/// packer's writes are done.
	#[test]
	fn one_packer_among_simultaneous_jobs() {
		for _ in 0..200 {
			let flag = AtomicU8::new(0);
			let packers = AtomicUsize::new(0);
			let data = AtomicUsize::new(0);
			let arrived = AtomicUsize::new(0);
			let n = 6;
			std::thread::scope(|s| {
				for _ in 0..n {
					s.spawn(|| {
						arrived.fetch_add(1, Ordering::SeqCst);
						while arrived.load(Ordering::SeqCst) < n {
							core::hint::spin_loop();
						}
						if claim_pack(&flag, true) != 2 {
							packers.fetch_add(1, Ordering::SeqCst);
							std::thread::sleep(std::time::Duration::from_micros(200));
							data.store(7, Ordering::Relaxed);
							flag.store(2, Ordering::Release);
						} else {
							assert_eq!(data.load(Ordering::Relaxed), 7);
						}
					});
				}
			});
			assert_eq!(packers.load(Ordering::SeqCst), 1);
		}
	}

	/// Jobs run one after another (no concurrency): nobody waits for a job that has not run yet.
	#[test]
	fn sequential_jobs_do_not_wait() {
		let flag = AtomicU8::new(0);
		assert_eq!(claim_pack(&flag, true), 0);
		flag.store(2, Ordering::Release);
		for _ in 0..3 {
			assert_eq!(claim_pack(&flag, true), 2);
		}
	}

	/// A job with nothing to pack from neither claims nor waits.
	#[test]
	fn not_packable_never_claims_or_waits() {
		let flag = AtomicU8::new(0);
		assert_eq!(claim_pack(&flag, false), 0);
		assert_eq!(flag.load(Ordering::SeqCst), 0);
		flag.store(1, Ordering::SeqCst);
		assert_eq!(claim_pack(&flag, false), 1);
	}
}

#[cfg(all(test, feature = "rayon"))]
mod tests_lockstep_fork {
	use super::*;
	use std::sync::atomic::AtomicUsize;

	/// A fork whose participants all start together (a spin barrier before `f(j)`), the worst
	/// case for jobs that share a packed row block: they used to pack it all at once.
	struct Lockstep(usize);
	impl Fork for Lockstep {
		fn width(&self) -> usize {
			self.0
		}
		fn run(&self, f: &(dyn Fn(usize) + Sync)) {
			let arrived = AtomicUsize::new(0);
			let n = self.0;
			std::thread::scope(|s| {
				for j in 0..n {
					let arrived = &arrived;
					s.spawn(move || {
						arrived.fetch_add(1, Ordering::SeqCst);
						while arrived.load(Ordering::SeqCst) < n {
							core::hint::spin_loop();
						}
						f(j);
					});
				}
			});
		}
	}

	/// A fork that runs the participants one after another on the calling thread (allowed by the
	/// [`Fork`] contract): the claim of a row block must not wait for a job that has not run yet.
	struct Sequential(usize);
	impl Fork for Sequential {
		fn width(&self) -> usize {
			self.0
		}
		fn run(&self, f: &(dyn Fn(usize) + Sync)) {
			for j in 0..self.0 {
				f(j);
			}
		}
	}

	fn product(m: usize, n: usize, k: usize, fork: Option<&dyn Fork>) -> Vec<f64> {
		let instr = if std::arch::is_x86_feature_detected!("avx512f") {
			InstrSet::Avx512
		} else if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
			InstrSet::Avx256
		} else {
			return Vec::new();
		};
		let a: Vec<f64> = (0..m * k).map(|i| (i % 7) as f64 - 3.0).collect();
		let b: Vec<f64> = (0..k * n).map(|i| (i % 5) as f64 - 2.0).collect();
		let mut c = vec![0.0f64; m * n];
		let alpha = 1.0f64;
		unsafe {
			macro_rules! go {
				($f:path, $last:expr) => {
					$f(
						DType::F64,
						IType::U64,
						instr,
						m,
						n,
						k,
						c.as_mut_ptr() as *mut (),
						1,
						m as isize,
						core::ptr::null(),
						core::ptr::null(),
						DstKind::Full,
						Accum::Replace,
						a.as_ptr() as *const (),
						1,
						m as isize,
						false,
						core::ptr::null(),
						0,
						b.as_ptr() as *const (),
						1,
						k as isize,
						false,
						&alpha as *const f64 as *const (),
						$last,
					)
				};
			}
			match fork {
				Some(f) => go!(gemm_with, f),
				None => go!(gemm, 1),
			}
		}
		c
	}

	#[test]
	fn forks_that_start_together_or_one_by_one_agree_with_serial() {
		for &(m, n, k) in &[(128, 128, 128), (130, 77, 50), (96, 200, 130), (33, 257, 64), (257, 40, 300)] {
			let want = product(m, n, k, None);
			if want.is_empty() {
				return;
			}
			for _ in 0..40 {
				assert_eq!(product(m, n, k, Some(&Lockstep(4))), want, "lockstep {m}x{n}x{k}");
			}
			assert_eq!(product(m, n, k, Some(&Sequential(4))), want, "sequential {m}x{n}x{k}");
		}
	}
}

#[cfg(test)]
mod packing_storage_tests {
	use super::*;
	use core::mem::MaybeUninit;

	struct SeqFork(usize);
	impl Fork for SeqFork {
		fn width(&self) -> usize {
			self.0
		}
		fn run(&self, f: &(dyn Fn(usize) + Sync)) {
			for j in 0..self.0 {
				f(j);
			}
		}
	}

	/// `gemm_with_stack` and `gemm_with_packing` never touch the thread-local `MEM` buffer.
	#[test]
	fn caller_supplied_entries_never_touch_thread_local_mem() {
		let instr = if std::arch::is_x86_feature_detected!("avx512f") {
			InstrSet::Avx512
		} else if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
			InstrSet::Avx256
		} else {
			return;
		};
		let (m, n, k) = (128usize, 128usize, 128usize);
		let a = vec![1.0f64; m * k];
		let b = vec![2.0f64; k * n];
		let alpha = 1.0f64;

		let cap_after_stack = std::thread::spawn(move || {
			let mut c = vec![0.0f64; m * n];
			let mut stack = vec![MaybeUninit::<u8>::uninit(); gemm_stack_bytes(DType::F64, instr, m, n, k)];
			// SAFETY: Buffers match `128x128x128` f64 column-major.
			unsafe {
				gemm_with_stack(
					DType::F64,
					IType::U64,
					instr,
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
					(&raw const alpha).cast(),
					&mut stack,
				);
			}
			MEM.with(|mem| mem.borrow().capacity())
		})
		.join()
		.unwrap();
		assert_eq!(cap_after_stack, 0, "gemm_with_stack allocated thread-local MEM");

		let a2 = vec![1.0f64; m * k];
		let b2 = vec![2.0f64; k * n];
		let cap_after_packing = std::thread::spawn(move || {
			let mut c = vec![0.0f64; m * n];
			let need = gemm_packing_bytes(DType::F64, instr, m, n, k);
			let mut s0 = vec![MaybeUninit::<u8>::uninit(); need];
			let mut s1 = vec![MaybeUninit::<u8>::uninit(); need];
			let mut scratch = vec![MaybeUninit::<u8>::uninit(); MilliScratch::required_for_domains(m, n, 2)];
			let mut domains = [
				PackDomain {
					participants: 0..2,
					storage: &mut s0,
				},
				PackDomain {
					participants: 2..4,
					storage: &mut s1,
				},
			];
			let fork = SeqFork(4);
			// SAFETY: Buffers match `128x128x128` f64 column-major.
			unsafe {
				gemm_with_packing(
					DType::F64,
					IType::U64,
					instr,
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
					a2.as_ptr().cast(),
					1,
					m as isize,
					false,
					null(),
					0,
					b2.as_ptr().cast(),
					1,
					k as isize,
					false,
					(&raw const alpha).cast(),
					&fork,
					MilliScratch::from_uninit(&mut scratch),
					&mut domains,
				);
			}
			MEM.with(|mem| mem.borrow().capacity())
		})
		.join()
		.unwrap();
		assert_eq!(cap_after_packing, 0, "gemm_with_packing allocated thread-local MEM");
	}

	/// `gemm_stack_bytes` covers the exact page requirement computed for the kernel plus
	/// `align_of::<Page>() - 1`, is monotone in the shape, and for `64x64x64` is well under one L3
	/// (in fact under one L2).
	#[test]
	fn stack_bytes_covers_kernel_pages_and_is_small_for_64_cubed() {
		let l2 = cache::CACHE_INFO[1].cache_bytes;
		let l3 = cache::CACHE_INFO[2].cache_bytes;
		for instr in [InstrSet::Avx256, InstrSet::Avx512] {
			for dtype in [DType::F32, DType::F64, DType::C32, DType::C64] {
				for (m, n, k) in [(1, 1, 1), (64, 64, 64), (256, 128, 96), (512, 512, 512), (4096, 64, 576)] {
					let (l1, r1) = pack_pages_for_orientation(dtype, instr, m, n, k, false, &GemmOverrides::default());
					let (l2p, r2p) = pack_pages_for_orientation(dtype, instr, n, m, k, false, &GemmOverrides::default());
					let exact = (l1 + r1).max(l2p + r2p) * size_of::<Page>() + (align_of::<Page>() - 1);
					let got = gemm_stack_bytes(dtype, instr, m, n, k);
					assert!(got >= exact, "{dtype:?} {instr:?} {m}x{n}x{k}: {got} < exact {exact}");
				}
				let s64 = gemm_stack_bytes(dtype, instr, 64, 64, 64);
				assert!(s64 < l2, "{dtype:?} {instr:?}: gemm_stack_bytes(64^3)={s64} >= L2={l2}");
				assert!(s64 * 16 < l3, "{dtype:?} {instr:?}: gemm_stack_bytes(64^3)={s64} not << L3={l3}");
				assert!(gemm_stack_bytes(dtype, instr, 65, 64, 64) >= s64);
				assert!(gemm_stack_bytes(dtype, instr, 64, 65, 64) >= s64);
				assert!(gemm_stack_bytes(dtype, instr, 64, 64, 65) >= s64);
			}
		}
	}

	/// The public monotone queries are at least the exact page requirement of every smaller shape
	/// on a grid (the exact internal query is the oracle), and never decrease along any axis.
	#[test]
	fn monotone_queries_cover_exact_pages_on_grid() {
		let dims = [
			1, 2, 7, 23, 24, 31, 32, 33, 47, 48, 49, 64, 65, 96, 128, 200, 257, 512, 513, 514, 1024, 2049, 4096,
		];
		let depths = [1, 2, 16, 32, 33, 64, 65, 255, 257, 511, 512, 513, 514, 1023, 1024];
		for instr in [InstrSet::Avx256, InstrSet::Avx512] {
			for dtype in [DType::F32, DType::F64, DType::C32, DType::C64] {
				let pad = align_of::<Page>() - 1;
				let mut prev_m = vec![0usize; dims.len() * dims.len() * depths.len()];
				let mut prev_p = vec![0usize; dims.len() * dims.len() * depths.len()];
				let at = |i: usize, j: usize, l: usize| (i * dims.len() + j) * depths.len() + l;
				for (i, &m) in dims.iter().enumerate() {
					for (j, &n) in dims.iter().enumerate() {
						for (l, &k) in depths.iter().enumerate() {
							let (l1, r1) = pack_pages_for_orientation(dtype, instr, m, n, k, false, &GemmOverrides::default());
							let (l2, r2) = pack_pages_for_orientation(dtype, instr, n, m, k, false, &GemmOverrides::default());
							let exact_stack = (l1 + r1).max(l2 + r2) * size_of::<Page>() + pad;
							let mut exact_pack_pages = 0usize;
							for parallel in [false, true] {
								let (a, b) = pack_pages_for_orientation(dtype, instr, m, n, k, parallel, &GemmOverrides::default());
								let (c, d) = pack_pages_for_orientation(dtype, instr, n, m, k, parallel, &GemmOverrides::default());
								exact_pack_pages = exact_pack_pages.max(a + b).max(c + d);
							}
							let exact_pack = exact_pack_pages * size_of::<Page>() + pad;
							let stack = gemm_stack_bytes(dtype, instr, m, n, k);
							let pack = gemm_packing_bytes(dtype, instr, m, n, k);
							assert!(stack >= exact_stack, "{dtype:?} {instr:?} {m}x{n}x{k}: stack {stack} < exact {exact_stack}");
							assert!(pack >= exact_pack, "{dtype:?} {instr:?} {m}x{n}x{k}: packing {pack} < exact {exact_pack}");
							let idx = at(i, j, l);
							prev_m[idx] = stack;
							prev_p[idx] = pack;
							if i > 0 {
								assert!(prev_m[at(i - 1, j, l)] <= stack);
								assert!(prev_p[at(i - 1, j, l)] <= pack);
							}
							if j > 0 {
								assert!(prev_m[at(i, j - 1, l)] <= stack);
								assert!(prev_p[at(i, j - 1, l)] <= pack);
							}
							if l > 0 {
								assert!(prev_m[at(i, j, l - 1)] <= stack);
								assert!(prev_p[at(i, j, l - 1)] <= pack);
							}
						}
					}
				}
			}
		}
	}

	/// With the Haswell packed AVX2 f64 and f32 drivers forced on, `gemm_with_stack` still matches
	/// `gemm(..., 1)` bit-for-bit across small, medium, and multi-k shapes using shape-sized
	/// stacks.
	#[test]
	fn forced_packed_avx2_drivers_match_gemm_with_shape_sized_stack() {
		if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
			return;
		}
		struct ResetGates;
		impl Drop for ResetGates {
			fn drop(&mut self) {
				packed_avx2::force_gate(0);
				packed_avx2_f32::force_gate(0);
			}
		}
		let _reset = ResetGates;
		packed_avx2::force_gate(1);
		packed_avx2_f32::force_gate(1);

		for (m, n, k) in [(64, 64, 64), (256, 192, 224), (300, 200, 576), (512, 512, 512)] {
			// f64
			{
				let a: Vec<f64> = (0..m * k).map(|i| ((i % 17) as f64 - 8.0) / 7.0).collect();
				let b: Vec<f64> = (0..k * n).map(|i| ((i % 13) as f64 - 6.0) / 11.0).collect();
				let alpha = 0.75f64;
				let mut want = vec![0.5f64; m * n];
				let mut got = want.clone();
				let mut stack = vec![MaybeUninit::<u8>::uninit(); gemm_stack_bytes(DType::F64, InstrSet::Avx256, m, n, k)];
				// SAFETY: Buffers match `(m, n, k)` f64 column-major.
				unsafe {
					gemm(
						DType::F64,
						IType::U64,
						InstrSet::Avx256,
						m,
						n,
						k,
						want.as_mut_ptr().cast(),
						1,
						m as isize,
						null(),
						null(),
						DstKind::Full,
						Accum::Add,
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
						(&raw const alpha).cast(),
						1,
					);
					gemm_with_stack(
						DType::F64,
						IType::U64,
						InstrSet::Avx256,
						m,
						n,
						k,
						got.as_mut_ptr().cast(),
						1,
						m as isize,
						null(),
						null(),
						DstKind::Full,
						Accum::Add,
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
						(&raw const alpha).cast(),
						&mut stack,
					);
				}
				assert!(want.iter().zip(&got).all(|(x, y)| x.to_bits() == y.to_bits()), "f64 {m}x{n}x{k}");
			}
			// f32
			{
				let a: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) / 7.0).collect();
				let b: Vec<f32> = (0..k * n).map(|i| ((i % 13) as f32 - 6.0) / 11.0).collect();
				let alpha = 0.75f32;
				let mut want = vec![0.5f32; m * n];
				let mut got = want.clone();
				let mut stack = vec![MaybeUninit::<u8>::uninit(); gemm_stack_bytes(DType::F32, InstrSet::Avx256, m, n, k)];
				// SAFETY: Buffers match `(m, n, k)` f32 column-major.
				unsafe {
					gemm(
						DType::F32,
						IType::U64,
						InstrSet::Avx256,
						m,
						n,
						k,
						want.as_mut_ptr().cast(),
						1,
						m as isize,
						null(),
						null(),
						DstKind::Full,
						Accum::Add,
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
						(&raw const alpha).cast(),
						1,
					);
					gemm_with_stack(
						DType::F32,
						IType::U64,
						InstrSet::Avx256,
						m,
						n,
						k,
						got.as_mut_ptr().cast(),
						1,
						m as isize,
						null(),
						null(),
						DstKind::Full,
						Accum::Add,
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
						(&raw const alpha).cast(),
						&mut stack,
					);
				}
				assert!(want.iter().zip(&got).all(|(x, y)| x.to_bits() == y.to_bits()), "f32 {m}x{n}x{k}");
			}
		}
	}

	/// With serial overrides active (including `kc < DEPTH_BLOCK` above the packed-driver floor),
	/// both `pack_pages_for_orientation` and `pack_pages_bound_for_orientation` skip the packed
	/// AVX2 driver branch so the stack/packing bounds always cover the exact page count.
	#[test]
	fn override_bounds_cover_exact_pages_above_packed_floor() {
		let pad = align_of::<Page>() - 1;
		let overrides_list = [
			GemmOverrides {
				kc: Some(64),
				..GemmOverrides::default()
			},
			GemmOverrides {
				kc: Some(128),
				pack_b: PackPolicy::Always,
				..GemmOverrides::default()
			},
			GemmOverrides {
				kc: Some(64),
				mc: Some(48),
				nc: Some(48),
				..GemmOverrides::default()
			},
		];
		for ov in &overrides_list {
			for dtype in [DType::F64, DType::F32] {
				for (m, n, k) in [(256, 256, 256), (512, 512, 512), (512, 256, 600)] {
					let (l1, r1) = pack_pages_for_orientation(dtype, InstrSet::Avx256, m, n, k, false, ov);
					let (l2, r2) = pack_pages_for_orientation(dtype, InstrSet::Avx256, n, m, k, false, ov);
					let exact_stack = (l1 + r1).max(l2 + r2) * size_of::<Page>() + pad;
					let bound_stack = gemm_stack_bound_with(dtype, InstrSet::Avx256, m, n, k, ov);
					assert!(
						bound_stack >= exact_stack,
						"{ov:?} {dtype:?} {m}x{n}x{k}: stack bound {bound_stack} < exact {exact_stack}"
					);
					let bound_pack = gemm_packing_bound_with(dtype, InstrSet::Avx256, m, n, k, ov);
					assert!(
						bound_pack >= exact_stack,
						"{ov:?} {dtype:?} {m}x{n}x{k}: packing bound {bound_pack} < exact {exact_stack}"
					);
				}
			}
		}
	}
}

#[cfg(all(test, feature = "rayon"))]
mod tests_milli_par_tiling {
	use super::*;

	/// The strip claim (#13, #71) applies at depth <= 64 to every orientation when there is more
	/// than one row job per strip and at least two strips per member of the domain's job range;
	/// above depth 64 it applies only to wide shapes with at least four strips per member, and the
	/// forced test override keeps the earlier two-strip threshold at every depth while `ForceOff`
	/// turns the claim off on the later blocks of `first`.
	#[test]
	fn strip_claim_predicate_exact_values() {
		use StripClaim::{Default, ForceOff, ForceOn};
		// above depth 64, wide claims with four strips per member; a non-wide shape stays per-job
		// unless forced
		assert!(claims_strips(65, 4, 0, 4 * 16, 4, true, Default));
		assert!(!claims_strips(65, 4, 0, 4 * 16, 4, false, Default));
		assert!(claims_strips(65, 4, 0, 4 * 16, 4, false, ForceOn));
		// at depth <= 64 every orientation keeps the old two-strip rule, including wide shapes
		assert!(claims_strips(64, 4, 0, 4 * 8, 4, false, Default));
		assert!(claims_strips(64, 4, 0, 4 * 8, 4, true, Default));
		assert!(!claims_strips(64, 4, 0, 4 * 7, 4, true, Default));
		assert!(!claims_strips(65, 4, 0, 4 * 8, 4, false, Default));
		// `ForceOff` (the later blocks of `GEMM_71_STRIPS=first`) claims nothing, even for wide
		// shapes that the default rule would claim at depth 65 or depth 64
		assert!(!claims_strips(65, 4, 0, 4 * 16, 4, true, ForceOff));
		assert!(!claims_strips(64, 4, 0, 4 * 8, 4, true, ForceOff));
		// one row job per strip: nothing to group
		assert!(!claims_strips(65, 1, 0, 100, 2, true, Default));
		// exactly four strips per member for a wide shape above depth 64, and one short of it
		assert!(claims_strips(65, 11, 0, 11 * 16, 4, true, Default));
		assert!(!claims_strips(65, 11, 0, 11 * 15, 4, true, Default));
		// exactly two strips per member for a small-depth block, and one short of it
		assert!(claims_strips(16, 11, 0, 11 * 8, 4, false, Default));
		assert!(!claims_strips(16, 11, 0, 11 * 7, 4, false, Default));
		// forced test override keeps two strips per member, and one short of it
		assert!(claims_strips(65, 11, 0, 11 * 8, 4, false, ForceOn));
		assert!(!claims_strips(65, 11, 0, 11 * 7, 4, false, ForceOn));
		// a domain range that starts and ends inside strips counts every strip it touches:
		// jobs 5..39 with 11 rows touch strips 0, 1, 2, 3
		assert!(claims_strips(65, 11, 5, 39, 1, true, Default));
		assert!(!claims_strips(65, 11, 5, 39, 2, true, Default));
		// an empty range never claims strips
		assert!(!claims_strips(65, 11, 7, 7, 1, true, Default));
	}

	/// The dispatch crossover across the widths: at depth <= 64 every orientation claims whole
	/// column strips with two strips per member; above depth 64 only wide shapes claim, with four
	/// strips per member.
	#[test]
	fn strip_claim_crossover_across_widths() {
		let rows = 4usize;
		for width in [2usize, 3, 4, 8, 16, 32, 48, 64, 96] {
			let enough = rows * (4 * width);
			let short = enough - rows;
			assert!(claims_strips(65, rows, 0, enough, width, true, StripClaim::Default), "width {width}: wide 4 strips/member");
			assert!(
				!claims_strips(65, rows, 0, short, width, true, StripClaim::Default),
				"width {width}: wide one strip short of 4/member"
			);
			let small_enough = rows * (2 * width);
			let small_short = small_enough - rows;
			for wide in [false, true] {
				assert!(
					claims_strips(64, rows, 0, small_enough, width, wide, StripClaim::Default),
					"width {width}: wide={wide} depth 64, 2 strips/member"
				);
				assert!(
					!claims_strips(64, rows, 0, small_short, width, wide, StripClaim::Default),
					"width {width}: wide={wide} one strip short of 2/member at depth 64"
				);
			}
			assert!(
				!claims_strips(65, rows, 0, small_enough, width, false, StripClaim::Default),
				"width {width}: non-wide depth 65 stays per-job"
			);
			let forced_enough = rows * (2 * width);
			assert!(
				claims_strips(65, rows, 0, forced_enough, width, false, StripClaim::ForceOn),
				"width {width}: forced 2 strips/member"
			);
			assert!(
				!claims_strips(65, rows, 0, forced_enough - rows, width, false, StripClaim::ForceOn),
				"width {width}: forced one strip short of 2/member"
			);
		}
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

	fn instr_sets() -> Vec<InstrSet> {
		let mut out = Vec::new();
		if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
			out.push(InstrSet::Avx256);
		}
		if std::arch::is_x86_feature_detected!("avx512f") {
			out.push(InstrSet::Avx512);
		}
		out
	}

	fn elem_bytes(dtype: DType) -> usize {
		match dtype {
			DType::F32 => 4,
			DType::F64 | DType::C32 => 8,
			DType::C64 => 16,
		}
	}

	/// Deterministic pseudo-random buffer of `len` elements of `dtype` in `[-1, 1)`.
	fn values(dtype: DType, len: usize, seed: u64) -> Vec<u64> {
		let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
		let mut next = || {
			x ^= x << 13;
			x ^= x >> 7;
			x ^= x << 17;
			(x >> 11) as f64 / (1u64 << 52) as f64 - 1.0
		};
		let words = (len * elem_bytes(dtype)).div_ceil(8).max(1);
		(0..words)
			.map(|_| match dtype {
				DType::F64 | DType::C64 => next().to_bits(),
				DType::F32 | DType::C32 => (next() as f32).to_bits() as u64 | ((next() as f32).to_bits() as u64) << 32,
			})
			.collect()
	}

	fn run_gemm(dtype: DType, instr: InstrSet, m: usize, n: usize, k: usize, fork: Option<&dyn Fork>) -> Vec<u8> {
		let lhs = values(dtype, m * k, 11);
		let rhs = values(dtype, k * n, 23);
		let alpha = values(dtype, 1, 37);
		let mut dst = vec![0u64; (m * n * elem_bytes(dtype)).div_ceil(8).max(1)];
		unsafe {
			match fork {
				Some(f) => gemm_with(
					dtype,
					IType::U64,
					instr,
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
					f,
				),
				None => gemm(
					dtype,
					IType::U64,
					instr,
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
					1,
				),
			}
		}
		let nbytes = m * n * elem_bytes(dtype);
		unsafe { core::slice::from_raw_parts(dst.as_ptr().cast::<u8>(), nbytes) }.to_vec()
	}

	/// `MilliPar`'s `tall` branch must be reachable for a full L3 row-panel handed down by
	/// `gemm_impl` (`row_chunk = l3 / 16 * 16`), and stay false for square, wide, or below-L3
	/// blocks.
	#[test]
	fn tall_branch_is_reachable_for_tall_block() {
		let host_l3 = CACHE_INFO[2].cache_bytes;
		// Test the host L3 plus fixed L3 sizes covering both `l3 % 16 == 0` and `l3 % 16 != 0`
		// (e.g. 32 MiB at f = 3 gives l3 = 21_845, row_chunk = 21_840; 52_848_208 B at f = 8
		// gives l3 = 12_902, row_chunk = 12_896).
		for l3_bytes in [host_l3, 36 * 1024 * 1024, 32 * 1024 * 1024, 52_848_208] {
			for &(depth, expected_f) in &[(64usize, 1usize), (192, 3), (320, 5), (512, 8)] {
				let sizeof = 8; // f64
				let mr = 12;
				let nr = 4;
				let n_threads = 4;
				let l3_rows = l3_bytes / sizeof / 64 / expected_f;
				let block_rows = l3_rows / 16 * 16;

				// A tall block of the exact height `gemm_impl` hands to `MilliPar::call`.
				let tall = milli_par_tiling(block_rows, 32, depth, mr, nr, sizeof, n_threads, l3_bytes, &GemmOverrides::default());
				assert!(
					tall.tall,
					"expected tall=true for l3_bytes={l3_bytes}, depth={depth}, block_rows={block_rows}"
				);
				assert!(!tall.wide);
				assert_eq!(tall.mf, 16 / expected_f);
				assert_eq!(tall.nf, 32 / nr);

				// Same height, square shape (`nrows < 3 * ncols / 2`): tall must stay false.
				let square = milli_par_tiling(
					block_rows,
					block_rows,
					depth,
					mr,
					nr,
					sizeof,
					n_threads,
					l3_bytes,
					&GemmOverrides::default(),
				);
				assert!(!square.tall, "square full-L3 block must not trigger tall");
				assert!(!square.wide);

				// Same height, just below the 3/2 aspect ratio boundary: tall must stay false.
				let ncols_too_wide = (2 * block_rows) / 3 + 2;
				let not_tall_enough = milli_par_tiling(
					block_rows,
					ncols_too_wide,
					depth,
					mr,
					nr,
					sizeof,
					n_threads,
					l3_bytes,
					&GemmOverrides::default(),
				);
				assert!(!not_tall_enough.tall);

				// Tall aspect ratio, one row short of the L3 block threshold: tall must stay false.
				let short_tall = milli_par_tiling(block_rows - 1, 32, depth, mr, nr, sizeof, n_threads, l3_bytes, &GemmOverrides::default());
				assert!(!short_tall.tall);

				// Wide block: wide=true, tall=false, mf=2.
				let wide = milli_par_tiling(64, 128, depth, mr, nr, sizeof, n_threads, l3_bytes, &GemmOverrides::default());
				assert!(!wide.tall);
				assert!(wide.wide);
				assert_eq!(wide.mf, 2);
				assert_eq!(wide.nf, 32 / nr);
			}
		}
	}

	/// A tall product that reaches `MilliPar::call` with `tall == true` must match serial `gemm`
	/// bitwise.
	#[test]
	fn tall_block_parallel_matches_serial_bitwise() {
		let instrs = instr_sets();
		if instrs.is_empty() {
			return;
		}
		let l3_bytes = CACHE_INFO[2].cache_bytes;
		let depth = 512usize;
		let sizeof = elem_bytes(DType::F64);
		let block_rows = (l3_bytes / sizeof / 64 / 8) / 16 * 16;
		let ncols = 16usize;

		let tiling = milli_par_tiling(block_rows, ncols, depth, 12, 4, sizeof, 2, l3_bytes, &GemmOverrides::default());
		assert!(tiling.tall, "test shape must reach the tall branch");
		assert_eq!(tiling.mf, 2);

		for instr in instrs {
			let serial = run_gemm(DType::F64, instr, block_rows, ncols, depth, None);
			let parallel = run_gemm(DType::F64, instr, block_rows, ncols, depth, Some(&ScopeFork(2)));
			assert_eq!(parallel, serial, "{instr:?} tall {block_rows}x{ncols}x{depth} differed from serial");
		}
	}

	/// For shapes where `tall` stays false, parallel `gemm_with` must remain bitwise identical to
	/// serial `gemm`.
	#[test]
	fn non_tall_shapes_bitwise_unchanged_against_serial() {
		let instrs = instr_sets();
		if instrs.is_empty() {
			return;
		}
		let l3_bytes = CACHE_INFO[2].cache_bytes;
		let shapes = [
			(64usize, 64usize, 64usize),
			(128, 96, 192),
			(96, 200, 130),
			(257, 40, 300),
			(120, 120, 513),
		];
		for instr in instrs {
			for dtype in [DType::F64, DType::F32, DType::C32, DType::C64] {
				let sizeof = elem_bytes(dtype);
				let (mr, nr) = match (instr, dtype) {
					(InstrSet::Avx256, DType::F32) => (24, 4),
					(InstrSet::Avx256, DType::F64) => (12, 4),
					(InstrSet::Avx256, DType::C32) => (12, 4),
					(InstrSet::Avx256, DType::C64) => (6, 4),
					(InstrSet::Avx512, DType::F32) => (96, 4),
					(InstrSet::Avx512, DType::F64) => (48, 4),
					(InstrSet::Avx512, DType::C32) => (48, 4),
					(InstrSet::Avx512, DType::C64) => (24, 4),
				};
				for &(m, n, k) in &shapes {
					let kc = Ord::min(k, DEPTH_BLOCK);
					assert!(
						!milli_par_tiling(m, n, kc, mr, nr, sizeof, 4, l3_bytes, &GemmOverrides::default()).tall,
						"{dtype:?} {m}x{n}x{k} unexpectedly hit tall",
					);
					let serial = run_gemm(dtype, instr, m, n, k, None);
					for width in [2, 4] {
						let parallel = run_gemm(dtype, instr, m, n, k, Some(&ScopeFork(width)));
						assert_eq!(
							parallel, serial,
							"{instr:?} {dtype:?} {m}x{n}x{k} width={width} differed from serial",
						);
					}
				}
			}
		}
	}
}

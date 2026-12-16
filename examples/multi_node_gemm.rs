//! Multi-node GEMM acceptance harness for #37 / #12.
//!
//! Run this on a host with at least two NUMA nodes (full width: every allowed CPU is one
//! participant, one L3 domain per node). It compares the per-node caller-supplied slabs of
//! `gemm_team` against `gemm_with_scratch`'s shared slab; the latter is the baseline to run under
//! `numactl --interleave=all`:
//!
//! ```text
//! cargo build --release --example multi_node_gemm
//! numactl --interleave=all target/release/examples/multi_node_gemm shared 1536 2048 4096
//! target/release/examples/multi_node_gemm per-node 1536 2048 4096
//! ```
//!
//! Both invocations pin participant `j` to the `j`-th allowed CPU, so the only difference is the
//! packing-slab placement. Each size is run once as a warm-up and then `REPS` times (default 3);
//! the fastest timed run is reported. This is a measurement harness only; it makes no claim on a
//! single-socket host.

#[cfg(not(target_os = "linux"))]
fn main() {
	eprintln!("multi_node_gemm is a Linux NUMA measurement harness");
}

#[cfg(target_os = "linux")]
fn main() {
	linux::main();
}

#[cfg(target_os = "linux")]
mod linux {
	use std::fs;
	use std::mem::MaybeUninit;
	use std::time::{Duration, Instant};

	use private_gemm_x86::{
		Accum, DType, DomainSlot, DstKind, Fork, IType, InstrSet, MilliScratch, gemm_team, gemm_team_scratch_bound, gemm_with_scratch,
	};

	unsafe extern "C" {
		fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
	}

	fn parse_cpu_list(list: &str) -> Vec<usize> {
		let mut cpus = Vec::new();
		for item in list.trim().split(',') {
			match item.split_once('-') {
				Some((a, b)) => {
					let (a, b) = (a.trim().parse::<usize>().unwrap(), b.trim().parse::<usize>().unwrap());
					cpus.extend(a..=b);
				},
				None => cpus.push(item.trim().parse::<usize>().unwrap()),
			}
		}
		cpus
	}

	fn allowed_cpus() -> Vec<usize> {
		let status = fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
		let list = status
			.lines()
			.find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
			.expect("Cpus_allowed_list in /proc/self/status");
		let mut cpus = parse_cpu_list(list);
		cpus.sort_unstable();
		cpus.dedup();
		cpus
	}

	fn node_cpus() -> Vec<Vec<usize>> {
		let allowed = allowed_cpus();
		let mut nodes: Vec<(usize, Vec<usize>)> = Vec::new();
		for entry in fs::read_dir("/sys/devices/system/node").expect("read /sys/devices/system/node") {
			let entry = entry.expect("node dir entry");
			let name = entry.file_name();
			let Some(id) = name.to_str().and_then(|s| s.strip_prefix("node")).and_then(|s| s.parse::<usize>().ok()) else {
				continue;
			};
			let Ok(list) = fs::read_to_string(entry.path().join("cpulist")) else {
				continue;
			};
			let cpus: Vec<usize> = parse_cpu_list(&list).into_iter().filter(|c| allowed.binary_search(c).is_ok()).collect();
			if !cpus.is_empty() {
				nodes.push((id, cpus));
			}
		}
		nodes.sort_unstable_by_key(|(id, _)| *id);
		nodes.into_iter().map(|(_, cpus)| cpus).collect()
	}

	fn pin_to(cpu: usize) {
		let mut mask = [0u8; 128];
		assert!(cpu / 8 < mask.len(), "CPU {cpu} does not fit the affinity mask");
		mask[cpu / 8] |= 1 << (cpu % 8);
		// SAFETY: `mask` is a valid bit mask of `mask.len()` bytes; pid 0 is the calling thread.
		let rc = unsafe { sched_setaffinity(0, mask.len(), mask.as_ptr()) };
		assert_eq!(rc, 0, "sched_setaffinity to CPU {cpu} failed");
	}

	struct PinnedFork {
		cpus: Vec<usize>,
	}

	impl Fork for PinnedFork {
		fn width(&self) -> usize {
			self.cpus.len()
		}

		fn run(&self, f: &(dyn Fn(usize) + Sync)) {
			std::thread::scope(|scope| {
				for (j, &cpu) in self.cpus.iter().enumerate() {
					scope.spawn(move || {
						pin_to(cpu);
						f(j);
					});
				}
			});
		}
	}

	fn instr() -> InstrSet {
		if is_x86_feature_detected!("avx512f") {
			InstrSet::Avx512
		} else {
			InstrSet::Avx256
		}
	}

	fn operands(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
		let lhs: Vec<f64> = (0..n * n).map(|i| ((i * 7919) % 1009) as f64 / 1009.0 - 0.5).collect();
		let rhs: Vec<f64> = (0..n * n).map(|i| ((i * 104729) % 1013) as f64 / 1013.0 - 0.5).collect();
		(rhs, lhs, vec![0.0; n * n])
	}

	#[allow(clippy::too_many_arguments)]
	unsafe fn team_product(
		instr: InstrSet,
		n: usize,
		lhs: &[f64],
		rhs: &[f64],
		dst: &mut [f64],
		alpha: f64,
		fork: &PinnedFork,
		slots: &[DomainSlot],
		storage: &mut [&mut [MaybeUninit<u8>]],
	) {
		let null = std::ptr::null::<()>();
		// SAFETY: all buffers are `n x n` f64 column-major and the slots/storage partition the fork.
		unsafe {
			gemm_team(
				DType::F64,
				IType::U64,
				instr,
				n,
				n,
				n,
				dst.as_mut_ptr().cast(),
				1,
				n as isize,
				null,
				null,
				DstKind::Full,
				Accum::Replace,
				lhs.as_ptr().cast(),
				1,
				n as isize,
				false,
				null,
				0,
				rhs.as_ptr().cast(),
				1,
				n as isize,
				false,
				&alpha as *const f64 as *const (),
				fork,
				slots,
				storage,
			);
		}
	}

	#[allow(clippy::too_many_arguments)]
	unsafe fn shared_product(
		instr: InstrSet,
		n: usize,
		lhs: &[f64],
		rhs: &[f64],
		dst: &mut [f64],
		alpha: f64,
		fork: &PinnedFork,
		scratch: &mut [u8],
	) {
		let null = std::ptr::null::<()>();
		// SAFETY: all buffers are `n x n` f64 column-major; `scratch` is sized by MilliScratch.
		unsafe {
			gemm_with_scratch(
				DType::F64,
				IType::U64,
				instr,
				n,
				n,
				n,
				dst.as_mut_ptr().cast(),
				1,
				n as isize,
				null,
				null,
				DstKind::Full,
				Accum::Replace,
				lhs.as_ptr().cast(),
				1,
				n as isize,
				false,
				null,
				0,
				rhs.as_ptr().cast(),
				1,
				n as isize,
				false,
				&alpha as *const f64 as *const (),
				fork,
				MilliScratch::new(scratch),
			);
		}
	}

	fn flops(n: usize) -> f64 {
		2.0 * (n as f64).powi(3)
	}

	fn best(reps: usize, mut run: impl FnMut() -> Duration) -> Duration {
		run(); // warm-up
		(0..reps).map(|_| run()).min().expect("reps >= 1")
	}

	pub fn main() {
		let args: Vec<String> = std::env::args().collect();
		let usage = "usage: multi_node_gemm <per-node|shared> [sizes...]";
		let mode = args.get(1).map(String::as_str).unwrap_or_else(|| {
			eprintln!("{usage}");
			std::process::exit(2);
		});
		let sizes: Vec<usize> = if args.len() > 2 {
			args[2..].iter().map(|a| a.parse().expect("size")).collect()
		} else {
			vec![1536, 2048, 4096]
		};
		let reps: usize = std::env::var("REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(3);

		let nodes = node_cpus();
		let mut slots = Vec::new();
		let mut cpus = Vec::new();
		for (domain, node) in nodes.iter().enumerate() {
			for (rank, &cpu) in node.iter().enumerate() {
				slots.push(DomainSlot {
					domain,
					rank,
					width: node.len(),
				});
				cpus.push(cpu);
			}
		}
		let fork = PinnedFork { cpus };
		let instr = instr();
		let max_n = *sizes.iter().max().expect("at least one size");
		let per_domain = gemm_team_scratch_bound(DType::F64, instr, max_n, max_n, max_n, 0).per_domain;
		println!(
			"mode={mode} instr={instr:?} width={} nodes={} cpus={:?} per_domain={per_domain}",
			fork.width(),
			nodes.len(),
			nodes
		);
		if nodes.len() < 2 {
			println!("note: fewer than two NUMA nodes; this run is not a multi-node measurement");
		}

		let mut domain_storage: Vec<Vec<MaybeUninit<u8>>> = (0..nodes.len().max(1))
			.map(|_| (0..per_domain).map(|_| MaybeUninit::uninit()).collect())
			.collect();
		let mut scratch = vec![0u8; MilliScratch::required(max_n, max_n)];

		for n in sizes {
			let (rhs, lhs, mut dst) = operands(n);
			let alpha = 1.0f64;
			let timed = match mode {
				"per-node" => {
					let mut storage: Vec<&mut [MaybeUninit<u8>]> = domain_storage.iter_mut().map(|s| s.as_mut_slice()).collect();
					best(reps, || {
						let t = Instant::now();
						// SAFETY: buffers match `n x n x n`; `storage` is per-domain and sized by
						// `per_domain` for the largest size.
						unsafe { team_product(instr, n, &lhs, &rhs, &mut dst, alpha, &fork, &slots, &mut storage) };
						let dt = t.elapsed();
						std::hint::black_box(&dst);
						dt
					})
				},
				"shared" => best(reps, || {
					let t = Instant::now();
					// SAFETY: buffers match `n x n x n` and `scratch` covers this product.
					unsafe { shared_product(instr, n, &lhs, &rhs, &mut dst, alpha, &fork, &mut scratch) };
					let dt = t.elapsed();
					std::hint::black_box(&dst);
					dt
				}),
				_ => {
					eprintln!("{usage}");
					std::process::exit(2);
				},
			};
			println!(
				"n={n} best={:.6}s gflops={:.1}",
				timed.as_secs_f64(),
				flops(n) / timed.as_secs_f64() / 1e9
			);
		}
	}
}

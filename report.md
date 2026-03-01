# PyTorch DataLoader Microbenchmark & Darshan I/O Analysis

**Technical Warm-Up Exercise — CERN-HSF GSoC 2026**  
**Project:** Characterizing I/O Performance for ML Data Loaders at Scale Using Darshan  

---

## 1. DataLoader Microbenchmark (Phases 1–3)

### Methodology
A synthetic dataset of 5,000 samples was generated as individual `.npy` files (each 48 KiB, shape 3×64×64, float32) with `seed=42` for reproducibility. A custom `SyntheticNpyDataset` class (inheriting `torch.utils.data.Dataset`) loads each sample from disk via `np.load()`. The `DataLoader` was configured with `batch_size=64`, `persistent_workers=True`, and `prefetch_factor=2`, iterating the full dataset once per configuration. A warm-up pass was run before timed measurement.

### Benchmark Results (CPU, PyTorch 2.9.1, Windows)

| Workers | Time (s) | Throughput (samples/s) | Scaling Efficiency (%) |
|:-------:|:--------:|:----------------------:|:---------------------:|
| 1       | 3.63     | 1,377.1                | 100.0                 |
| 2       | 4.43     | 1,129.2                | 41.0                  |
| 4       | 9.30     | 537.8                  | 9.8                   |
| 8       | 17.11    | 292.3                  | 2.7                   |

**Key findings:** Single-worker loading is fastest for this workload. Adding workers *decreases* throughput due to: (1) multiprocessing overhead (spawning processes, serializing tensors through queues), (2) disk contention from concurrent reads on the same drive, (3) the per-sample I/O (48 KiB) is too small for parallelism to amortize the overhead. On HPC systems with parallel filesystems and larger samples, multi-worker loading typically shows benefit, but for small per-file I/O on local storage, single-threaded is optimal.

---

## 2. Darshan I/O Analysis

### Overview
Five Darshan summary reports from PyTorch FashionMNIST training on the LCRC HPC system (batch_size=64, 10 epochs) with 1, 2, 4, 8, and 32 threads were analyzed.

### Key Metrics

| Threads | Runtime (s) | Bytes Read | I/O Bandwidth | Scaling Efficiency |
|:-------:|:-----------:|:----------:|:-------------:|:-----------------:|
| 1       | 244.40      | 52.58 MiB  | 126.61 MiB/s  | 100.0%            |
| 2       | 298.64      | 52.58 MiB  | 242.81 MiB/s  | 40.9%             |
| 4       | 209.87      | 52.58 MiB  | 507.56 MiB/s  | 29.1%             |
| 8       | 215.18      | 52.58 MiB  | 474.52 MiB/s  | 14.2%             |
| 32      | 228.32      | 52.58 MiB  | 473.50 MiB/s  | 3.3%              |

*All runs access 8 files (5 read-only, 2 write-only). Common write access sizes are 75–90 bytes (STDERR logging).*

### Analysis

**Q1: Does I/O scale proportionally?**  
No. I/O bandwidth peaks at 4 threads (507.6 MiB/s ≈ 4× baseline), then *degrades* at 8 and 32 threads. The 2-thread config shows a longer runtime (298.6s vs. 244.4s) despite higher bandwidth — thread spawning overhead exceeds gains for this small dataset. Scaling efficiency drops: 100% → 41% → 29% → 14% → 3.3%.

**Q2: Filesystem-level issues at scale?**  
(1) *Metadata contention*: all ranks open the same 8 files, causing lock contention on parallel filesystems. (2) *Redundant I/O*: each rank reads the full 52.58 MiB instead of sharding. (3) *Small writes* (75–90 bytes for logging) amplify metadata overhead. (4) *OST contention* on shared storage.

**Q3: Improvements for scalability?**  
(1) **Data sharding** (DistributedSampler) so each rank reads unique data. (2) **Larger I/O granularity** via optimized formats (HDF5 chunked, WebDataset, memory-mapped binaries). (3) **Node-local staging** to NVMe/SSD. (4) **Tune worker count** empirically (4 threads optimal here). (5) **Reduce metadata ops** with persistent file handles and suppress verbose logging.

---

## 3. Conclusions

Both the local benchmark and Darshan analysis demonstrate the same principle: **increasing parallelism does not guarantee I/O scaling.** On local storage with small files, single-threaded access is optimal. On HPC parallel filesystems, performance peaks at 4 threads then degrades. For production HEP workflows with large datasets, the key optimizations are data sharding, node-local staging, and format optimization to maximize sequential read bandwidth.

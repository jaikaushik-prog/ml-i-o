#!/usr/bin/env python3
"""
Phase 2 & 3: PyTorch DataLoader Microbenchmark
Benchmarks data loading performance with varying num_workers configurations.

Measures:
  - Total iteration time (one full epoch, excluding initialization)
  - Samples per second (throughput)
  - Scaling efficiency: E = T1 / (n * Tn) * 100

Usage:
    python benchmark.py --data_dir ./synthetic_data --batch_size 64 --num_workers 1 2 4 8
"""

import argparse
import glob
import json
import os
import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class SyntheticNpyDataset(Dataset):
    """
    Custom PyTorch Dataset that loads individual .npy sample files from disk.
    
    Directory structure:
      data_dir/
        samples/
          sample_000000.npy
          sample_000001.npy
          ...
        labels.npy
    
    Each .npy file is a single sample (e.g., shape (3, 64, 64), float32).
    Labels are stored in a single file and loaded into memory at init.
    """

    def __init__(self, data_dir: str):
        """
        Args:
            data_dir: Directory containing 'samples/' subdir and 'labels.npy'.
        """
        self.data_dir = data_dir
        self.samples_dir = os.path.join(data_dir, "samples")
        
        # Index all sample files
        self.file_paths = sorted(glob.glob(os.path.join(self.samples_dir, "sample_*.npy")))
        if not self.file_paths:
            raise FileNotFoundError(f"No sample_*.npy files found in {self.samples_dir}")

        # Load labels into memory (small file)
        labels_path = os.path.join(data_dir, "labels.npy")
        if os.path.exists(labels_path):
            self.labels = np.load(labels_path)
        else:
            self.labels = np.zeros(len(self.file_paths), dtype=np.int64)

        print(f"Dataset: {len(self.file_paths)} samples from {self.samples_dir}")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        # Load sample from disk — this is the I/O operation we benchmark
        data = np.load(self.file_paths[idx])
        data_tensor = torch.from_numpy(data)
        label_tensor = torch.tensor(self.labels[idx], dtype=torch.long)
        return data_tensor, label_tensor


def run_benchmark(data_dir: str, num_workers: int, batch_size: int = 64) -> dict:
    """
    Run a single benchmark configuration.
    
    Args:
        data_dir: Path to dataset directory
        num_workers: Number of DataLoader worker processes
        batch_size: Batch size for DataLoader
    
    Returns:
        Dictionary with benchmark results
    """
    # Create dataset
    dataset = SyntheticNpyDataset(data_dir)
    
    # Create DataLoader with specified configuration
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    loader = DataLoader(dataset, **loader_kwargs)

    total_samples = len(dataset)
    total_batches = len(loader)

    print(f"\n{'='*60}")
    print(f"  Benchmark: num_workers = {num_workers}")
    print(f"{'='*60}")
    print(f"  Batch size:     {batch_size}")
    print(f"  Total samples:  {total_samples}")
    print(f"  Total batches:  {total_batches}")
    
    # Warm-up: iterate a few batches to exclude initialization overhead
    print(f"  Warming up...")
    warmup_iter = iter(loader)
    for _ in range(min(3, total_batches)):
        try:
            _ = next(warmup_iter)
        except StopIteration:
            break
    del warmup_iter

    # Re-create loader for clean measurement
    loader = DataLoader(dataset, **loader_kwargs)

    # Timed run: iterate full dataset once (one epoch)
    print(f"  Running timed epoch...")
    
    start_time = time.perf_counter()
    
    samples_loaded = 0
    for batch_idx, (data, labels) in enumerate(loader):
        samples_loaded += data.shape[0]
    
    end_time = time.perf_counter()
    
    total_time = end_time - start_time
    throughput = samples_loaded / total_time

    result = {
        "num_workers": num_workers,
        "batch_size": batch_size,
        "total_samples": samples_loaded,
        "total_batches": total_batches,
        "total_time_s": round(total_time, 4),
        "throughput_samples_per_s": round(throughput, 2),
    }

    print(f"  Results:")
    print(f"    Total time:   {total_time:.4f} s")
    print(f"    Throughput:   {throughput:.2f} samples/s")
    print(f"    Samples:      {samples_loaded}")

    return result


def compute_scaling_efficiency(results: list) -> list:
    """
    Compute scaling efficiency E = T1 / (n * Tn) * 100 for each configuration.
    """
    t1 = None
    for r in results:
        if r["num_workers"] == 1:
            t1 = r["total_time_s"]
            break
    
    if t1 is None:
        t1 = results[0]["total_time_s"]

    for r in results:
        n = max(r["num_workers"], 1)
        tn = r["total_time_s"]
        efficiency = (t1 / (n * tn)) * 100
        r["scaling_efficiency_pct"] = round(efficiency, 2)

    return results


def print_summary_table(results: list):
    """Print a formatted summary table of all benchmark results."""
    print(f"\n{'='*80}")
    print(f"  BENCHMARK SUMMARY")
    print(f"{'='*80}")
    header = f"{'Workers':>8} | {'Time (s)':>10} | {'Throughput (s/s)':>16} | {'Efficiency (%)':>15}"
    print(header)
    print("-" * len(header))
    for r in results:
        eff = r.get('scaling_efficiency_pct', 'N/A')
        eff_str = f"{eff:.1f}" if isinstance(eff, (int, float)) else str(eff)
        print(f"{r['num_workers']:>8} | {r['total_time_s']:>10.4f} | "
              f"{r['throughput_samples_per_s']:>16.2f} | "
              f"{eff_str:>15}")
    print(f"{'='*80}")


def main():
    parser = argparse.ArgumentParser(description="PyTorch DataLoader Microbenchmark")
    parser.add_argument("--data_dir", type=str, default="./synthetic_data",
                        help="Directory containing dataset (default: ./synthetic_data)")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for DataLoader (default: 64)")
    parser.add_argument("--num_workers", type=int, nargs="+", default=[1, 2, 4, 8],
                        help="List of num_workers values to benchmark (default: 1 2 4 8)")
    parser.add_argument("--output", type=str, default="benchmark_results.json",
                        help="Output file for results (default: benchmark_results.json)")
    args = parser.parse_args()

    print(f"PyTorch DataLoader Microbenchmark")
    print(f"  PyTorch version: {torch.__version__}")
    print(f"  CUDA available:  {torch.cuda.is_available()}")
    print(f"  Data directory:  {args.data_dir}")
    print(f"  Batch size:      {args.batch_size}")
    print(f"  Worker configs:  {args.num_workers}")

    results = []
    for nw in sorted(args.num_workers):
        result = run_benchmark(args.data_dir, nw, args.batch_size)
        results.append(result)

    # Compute scaling efficiency
    results = compute_scaling_efficiency(results)

    # Print summary
    print_summary_table(results)

    # Save results
    output_data = {
        "benchmark_config": {
            "batch_size": args.batch_size, 
            "data_dir": args.data_dir,
            "pytorch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "results": results
    }
    
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Phase 1: Synthetic Dataset Generation
Generates a reproducible synthetic dataset of individual .npy files for
PyTorch DataLoader I/O benchmarking.

Each file is a single sample stored as a raw numpy binary, enabling
fast random-access I/O during benchmarking.

Usage:
    python generate_dataset.py --output_dir ./synthetic_data --num_samples 5000 --sample_shape 3 64 64
"""

import argparse
import os
import time
import numpy as np


def generate_dataset(output_dir: str, num_samples: int, sample_shape: tuple, seed: int = 42):
    """
    Generate a synthetic dataset as individual .npy files.
    
    Args:
        output_dir: Directory to save the generated files
        num_samples: Number of samples to generate
        sample_shape: Shape of each sample (e.g., (3, 64, 64) for images)
        seed: Random seed for reproducibility
    """
    np.random.seed(seed)
    
    data_dir = os.path.join(output_dir, "samples")
    os.makedirs(data_dir, exist_ok=True)

    sample_bytes = int(np.prod(sample_shape)) * 4  # float32 = 4 bytes
    total_bytes_estimate = num_samples * sample_bytes

    print(f"Dataset Generation Configuration:")
    print(f"  Output directory:    {data_dir}")
    print(f"  Number of samples:   {num_samples}")
    print(f"  Sample shape:        {sample_shape}")
    print(f"  Sample size:         {sample_bytes / 1024:.1f} KiB")
    print(f"  Estimated total:     {total_bytes_estimate / (1024**3):.2f} GB")
    print(f"  Random seed:         {seed}")
    print()

    # Create label file
    labels = np.random.randint(0, 10, size=num_samples).astype(np.int64)
    labels_path = os.path.join(output_dir, "labels.npy")
    np.save(labels_path, labels)

    total_generated = 0
    start_time = time.time()

    for i in range(num_samples):
        sample = np.random.randn(*sample_shape).astype(np.float32)
        filepath = os.path.join(data_dir, f"sample_{i:06d}.npy")
        np.save(filepath, sample)
        total_generated += os.path.getsize(filepath)

        if (i + 1) % 500 == 0 or i == num_samples - 1:
            elapsed = time.time() - start_time
            speed = total_generated / (1024**2 * elapsed) if elapsed > 0 else 0
            print(f"  [{i+1}/{num_samples}] "
                  f"Total: {total_generated / (1024**3):.2f} GB | "
                  f"Speed: {speed:.1f} MB/s")

    elapsed = time.time() - start_time
    print(f"\nDataset generation complete!")
    print(f"  Total size:    {total_generated / (1024**3):.2f} GB")
    print(f"  Total samples: {num_samples}")
    print(f"  Total time:    {elapsed:.1f}s")
    print(f"  Labels saved:  {labels_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic dataset for DataLoader benchmarking")
    parser.add_argument("--output_dir", type=str, default="./synthetic_data",
                        help="Output directory for dataset files (default: ./synthetic_data)")
    parser.add_argument("--num_samples", type=int, default=5000,
                        help="Number of samples to generate (default: 5000)")
    parser.add_argument("--sample_shape", type=int, nargs="+", default=[3, 64, 64],
                        help="Shape of each sample (default: 3 64 64)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    args = parser.parse_args()

    generate_dataset(args.output_dir, args.num_samples, tuple(args.sample_shape), args.seed)

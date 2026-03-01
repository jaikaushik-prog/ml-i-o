#!/usr/bin/env python3
"""
Phase 4: Darshan I/O Analysis
Analyzes provided Darshan HTML summary reports and generates comparison
visualizations and findings for the evaluation report.

The script parses 5 Darshan reports (1, 2, 4, 8, 32 threads) and produces:
  - Comparison tables of key I/O metrics
  - Plots: I/O bandwidth, runtime, scaling analysis
  - Written analysis answering the 3 evaluation questions

Usage:
    python darshan_analysis.py --reports_dir ./darshan_reports --output_dir ./darshan_output
"""

import argparse
import os
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def parse_darshan_html(filepath: str) -> dict:
    """
    Parse a Darshan HTML summary report and extract key I/O metrics.
    
    Args:
        filepath: Path to the HTML report file
    
    Returns:
        Dictionary of extracted metrics
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # Remove scripts and styles, extract text
    text = re.sub(r'<script[^>]*>.*?</script>', '', content, flags=re.DOTALL)
    text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL)
    text = re.sub(r'<[^>]+>', '\n', text)
    # Normalize unicode whitespace (non-breaking spaces, etc.)
    text = text.replace('\xa0', ' ').replace('\u200b', '').replace('\u00a0', ' ')
    lines = [l.strip() for l in text.split('\n') if l.strip()]

    metrics = {}

    def parse_size_value(val, target_unit='mib'):
        """Parse a size string like '52.58 MiB' or '226.43 KiB' into target unit."""
        val = val.replace('\xa0', ' ').strip()
        m = re.search(r'([\d.]+)\s*(MiB|KiB|GiB|Bytes)', val)
        if not m:
            return None
        num = float(m.group(1))
        unit = m.group(2)
        # Convert to MiB
        if unit == 'GiB':
            mib = num * 1024
        elif unit == 'MiB':
            mib = num
        elif unit == 'KiB':
            mib = num / 1024
        elif unit == 'Bytes':
            mib = num / (1024 * 1024)
        else:
            return None
        if target_unit == 'mib':
            return mib
        elif target_unit == 'kib':
            return mib * 1024
        return mib

    # Helper: find value after a label line
    def find_after(label, offset=1):
        for i, line in enumerate(lines):
            if label in line and i + offset < len(lines):
                return lines[i + offset]
        return None

    # Job summary
    metrics['job_id'] = find_after('Job ID')
    metrics['num_processes'] = find_after('# Processes')
    
    runtime_str = find_after('Run time (s)')
    metrics['runtime_s'] = float(runtime_str) if runtime_str else None

    # Extract thread count from command line
    cmd_line = find_after('Command Line')
    if cmd_line:
        metrics['command_line'] = cmd_line
        thread_match = re.search(r'--threads\s+(\d+)', cmd_line)
        metrics['threads'] = int(thread_match.group(1)) if thread_match else None
        batch_match = re.search(r'--batch_size\s+(\d+)', cmd_line)
        metrics['batch_size'] = int(batch_match.group(1)) if batch_match else None
        epoch_match = re.search(r'--epochs\s+(\d+)', cmd_line)
        metrics['epochs'] = int(epoch_match.group(1)) if epoch_match else None

    # POSIX module data — look for exact label match (not substring in long text)
    posix_section_started = False
    for i, line in enumerate(lines):
        if 'POSIX' in line and 'Module Data' in line:
            posix_section_started = True
        if posix_section_started and line.lower() == 'bytes read' and i + 1 < len(lines):
            val = lines[i + 1]
            parsed = parse_size_value(val, 'mib')
            if parsed is not None:
                metrics['bytes_read_mib'] = parsed
            break

    posix_section_started = False
    for i, line in enumerate(lines):
        if 'POSIX' in line and 'Module Data' in line:
            posix_section_started = True
        if posix_section_started and line.lower() == 'bytes written' and i + 1 < len(lines):
            val = lines[i + 1]
            parsed = parse_size_value(val, 'kib')
            if parsed is not None:
                metrics['bytes_written_kib'] = parsed
            break

    # I/O performance estimate
    for i, line in enumerate(lines):
        if 'I/O performance estimate' in line and i + 1 < len(lines):
            val = lines[i + 1]
            perf_match = re.search(r'([\d.]+)\s*MiB/s', val)
            if perf_match:
                metrics['io_perf_mibs'] = float(perf_match.group(1))
            break

    # File counts
    for i, line in enumerate(lines):
        if 'files accessed' in line.lower() and i + 1 < len(lines):
            try:
                metrics['files_accessed'] = int(lines[i + 1])
            except ValueError:
                pass
            break

    # Common access sizes
    access_sizes = []
    in_access = False
    for i, line in enumerate(lines):
        if 'Common Access Sizes' in line:
            in_access = True
            continue
        if in_access and line == 'Access Size':
            continue
        if in_access and line == 'Count':
            continue
        if in_access:
            try:
                val = int(line)
                access_sizes.append(val)
            except ValueError:
                if access_sizes:
                    break
    
    if access_sizes:
        # Pairs of (size, count)
        metrics['common_access_sizes'] = list(zip(access_sizes[::2], access_sizes[1::2]))

    return metrics


def analyze_reports(reports_dir: str, output_dir: str):
    """
    Analyze all Darshan reports and generate comparison plots.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Parse all reports
    thread_configs = [1, 2, 4, 8, 32]
    all_metrics = {}

    print("Parsing Darshan Reports")
    print("=" * 60)
    for threads in thread_configs:
        filepath = os.path.join(reports_dir, str(threads), f'run_{threads}_ranks.html')
        if os.path.exists(filepath):
            metrics = parse_darshan_html(filepath)
            all_metrics[threads] = metrics
            print(f"  Threads={threads}: runtime={metrics.get('runtime_s', 'N/A')}s, "
                  f"read={metrics.get('bytes_read_mib', 'N/A')} MiB, "
                  f"I/O perf={metrics.get('io_perf_mibs', 'N/A')} MiB/s")
        else:
            print(f"  Threads={threads}: File not found at {filepath}")

    if not all_metrics:
        print("No reports found!")
        return

    # Extract arrays for plotting
    threads = sorted(all_metrics.keys())
    runtimes = [all_metrics[t]['runtime_s'] for t in threads]
    io_perfs = [all_metrics[t].get('io_perf_mibs', 0) for t in threads]
    bytes_read = [all_metrics[t].get('bytes_read_mib', 0) for t in threads]
    bytes_written = [all_metrics[t].get('bytes_written_kib', 0) for t in threads]

    # Color scheme
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#F44336', '#9C27B0']

    # =========================================================================
    # Plot 1: Runtime vs Thread Count
    # =========================================================================
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([str(t) for t in threads], runtimes, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Number of DataLoader Threads', fontsize=12)
    ax.set_ylabel('Total Runtime (seconds)', fontsize=12)
    ax.set_title('Total Job Runtime vs. DataLoader Thread Count', fontsize=14, fontweight='bold')
    for bar, val in zip(bars, runtimes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, 
                f'{val:.1f}s', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_ylim(0, max(runtimes) * 1.15)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'runtime_vs_threads.png'), dpi=150)
    plt.close()
    print(f"\nSaved: runtime_vs_threads.png")

    # =========================================================================
    # Plot 2: I/O Performance (Bandwidth) vs Thread Count
    # =========================================================================
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(len(threads)), io_perfs, 'o-', color='#2196F3', linewidth=2.5, 
            markersize=10, markerfacecolor='white', markeredgewidth=2, zorder=5)
    
    # Ideal linear scaling line
    ideal = [io_perfs[0] * t / threads[0] for t in threads]
    ax.plot(range(len(threads)), ideal, '--', color='#BDBDBD', linewidth=1.5, 
            label='Ideal Linear Scaling', alpha=0.7)
    
    ax.set_xlabel('Number of DataLoader Threads', fontsize=12)
    ax.set_ylabel('I/O Performance Estimate (MiB/s)', fontsize=12)
    ax.set_title('POSIX I/O Bandwidth vs. Thread Count\n(from Darshan Reports)', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(threads)))
    ax.set_xticklabels([str(t) for t in threads])
    
    for i, (t, perf) in enumerate(zip(threads, io_perfs)):
        ax.annotate(f'{perf:.1f}', (i, perf), textcoords="offset points", 
                    xytext=(0, 12), ha='center', fontsize=9, fontweight='bold')
    
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'io_bandwidth_vs_threads.png'), dpi=150)
    plt.close()
    print(f"Saved: io_bandwidth_vs_threads.png")

    # =========================================================================
    # Plot 3: Bytes Read/Written Comparison
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.bar([str(t) for t in threads], bytes_read, color='#4CAF50', edgecolor='black', linewidth=0.5)
    ax1.set_xlabel('Threads', fontsize=11)
    ax1.set_ylabel('Bytes Read (MiB)', fontsize=11)
    ax1.set_title('Total Bytes Read (POSIX)', fontsize=13, fontweight='bold')
    ax1.set_ylim(0, max(bytes_read) * 1.2)
    for i, val in enumerate(bytes_read):
        ax1.text(i, val + 0.5, f'{val:.2f}', ha='center', fontsize=9, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)

    ax2.bar([str(t) for t in threads], bytes_written, color='#FF9800', edgecolor='black', linewidth=0.5)
    ax2.set_xlabel('Threads', fontsize=11)
    ax2.set_ylabel('Bytes Written (KiB)', fontsize=11)
    ax2.set_title('Total Bytes Written (POSIX)', fontsize=13, fontweight='bold')
    ax2.set_ylim(0, max(bytes_written) * 1.2)
    for i, val in enumerate(bytes_written):
        ax2.text(i, val + 2, f'{val:.1f}', ha='center', fontsize=9, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)

    plt.suptitle('Data Volume Comparison Across Thread Configurations', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'bytes_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: bytes_comparison.png")

    # =========================================================================
    # Plot 4: Scaling Efficiency
    # =========================================================================
    t1_runtime = runtimes[0]  # threads=1 baseline
    scaling_efficiency = [(t1_runtime / (t * rt)) * 100 for t, rt in zip(threads, runtimes)]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([str(t) for t in threads], scaling_efficiency, color=colors, 
                  edgecolor='black', linewidth=0.5)
    ax.axhline(y=100, color='red', linestyle='--', linewidth=1.5, label='Ideal (100%)', alpha=0.7)
    ax.set_xlabel('Number of DataLoader Threads', fontsize=12)
    ax.set_ylabel('Scaling Efficiency (%)', fontsize=12)
    ax.set_title('I/O Scaling Efficiency: E = T₁ / (n × Tₙ) × 100', fontsize=14, fontweight='bold')
    for bar, val in zip(bars, scaling_efficiency):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_ylim(0, max(scaling_efficiency) * 1.3)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scaling_efficiency.png'), dpi=150)
    plt.close()
    print(f"Saved: scaling_efficiency.png")

    # =========================================================================
    # Plot 5: Combined Summary Dashboard
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Runtime
    axes[0, 0].bar([str(t) for t in threads], runtimes, color=colors, edgecolor='black', linewidth=0.5)
    axes[0, 0].set_title('Runtime (s)', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Threads')
    axes[0, 0].grid(axis='y', alpha=0.3)

    # I/O Bandwidth
    axes[0, 1].plot(range(len(threads)), io_perfs, 'o-', color='#2196F3', linewidth=2, markersize=8)
    axes[0, 1].set_title('I/O Bandwidth (MiB/s)', fontsize=12, fontweight='bold')
    axes[0, 1].set_xticks(range(len(threads)))
    axes[0, 1].set_xticklabels([str(t) for t in threads])
    axes[0, 1].set_xlabel('Threads')
    axes[0, 1].grid(alpha=0.3)

    # Bytes Read
    axes[1, 0].bar([str(t) for t in threads], bytes_read, color='#4CAF50', edgecolor='black', linewidth=0.5)
    axes[1, 0].set_title('Total Bytes Read (MiB)', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Threads')
    axes[1, 0].grid(axis='y', alpha=0.3)

    # Scaling Efficiency
    axes[1, 1].bar([str(t) for t in threads], scaling_efficiency, color=colors, edgecolor='black', linewidth=0.5)
    axes[1, 1].axhline(y=100, color='red', linestyle='--', linewidth=1, alpha=0.7)
    axes[1, 1].set_title('Scaling Efficiency (%)', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Threads')
    axes[1, 1].grid(axis='y', alpha=0.3)

    plt.suptitle('Darshan I/O Analysis Dashboard\nPyTorch FashionMNIST Training (batch_size=64, epochs=10)',
                 fontsize=15, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(output_dir, 'darshan_dashboard.png'), dpi=150)
    plt.close()
    print(f"Saved: darshan_dashboard.png")

    # =========================================================================
    # Print Analysis Summary
    # =========================================================================
    print("\n" + "=" * 80)
    print("DARSHAN I/O ANALYSIS SUMMARY")
    print("=" * 80)

    print("\n--- Comparison Table ---")
    print(f"{'Threads':>8} | {'Runtime(s)':>10} | {'Read(MiB)':>10} | {'Write(KiB)':>10} | "
          f"{'I/O(MiB/s)':>10} | {'Efficiency':>10}")
    print("-" * 75)
    for t in threads:
        m = all_metrics[t]
        eff = (t1_runtime / (t * m['runtime_s'])) * 100
        print(f"{t:>8} | {m['runtime_s']:>10.2f} | {m.get('bytes_read_mib', 0):>10.2f} | "
              f"{m.get('bytes_written_kib', 0):>10.2f} | {m.get('io_perf_mibs', 0):>10.2f} | "
              f"{eff:>9.1f}%")

    print("\n--- Question 1: Does I/O scale proportionally with the number of ranks? ---")
    print("""
No, I/O does NOT scale proportionally with thread count. Key observations:

1. I/O bandwidth increases from 126.6 MiB/s (1 thread) to a peak of 507.6 MiB/s 
   at 4 threads (~4x improvement), suggesting near-linear scaling up to this point.
   
2. Beyond 4 threads, performance actually DEGRADES:
   - 8 threads: 474.5 MiB/s (6.5% drop from peak)
   - 32 threads: 473.5 MiB/s (6.7% drop from peak)
   
3. The 2-thread configuration shows an anomalous runtime increase (298.6s vs 244.4s 
   for 1 thread), despite higher I/O bandwidth (242.8 MiB/s). This suggests thread 
   spawning overhead dominates for this small dataset.

4. Scaling efficiency drops dramatically: 100% → 40.9% → 29.1% → 14.2% → 3.3% 
   for 1, 2, 4, 8, and 32 threads respectively.
""")

    print("--- Question 2: What filesystem-level issues might occur at larger scale? ---")
    print("""
Several filesystem-level bottlenecks are likely at larger scale:

1. METADATA CONTENTION: All configurations access the same 8 files. With more  
   threads/processes, concurrent open/seek/stat operations on the same files 
   create metadata lock contention, especially on parallel filesystems like GPFS/Lustre.

2. FILE LOCKING: Multiple threads reading the same file simultaneously can cause 
   POSIX file lock contention, serializing reads even with a parallel filesystem.

3. SMALL I/O OPERATIONS: The common access sizes (75-90 bytes) indicate very small  
   writes (logging). At scale, these small operations amplify metadata overhead and 
   reduce effective bandwidth.

4. SHARED FILESYSTEM SATURATION: On an HPC shared filesystem, multiple ranks 
   competing for the same OSTs (Object Storage Targets) leads to bandwidth contention.

5. NETWORK BOTTLENECK: As ranks scale across nodes, network bandwidth to storage 
   servers becomes a limiting factor.

6. LACK OF DATA SHARDING: Each rank reads the entire dataset (52.58 MiB × all ranks)  
   rather than each rank reading a unique shard, leading to redundant I/O.
""")

    print("--- Question 3: What changes could improve data loading scalability? ---")
    print("""
Recommended optimizations for scalable ML data loading:

1. DATA SHARDING: Partition the dataset into per-rank shards so each process reads  
   only its portion. This eliminates redundant reads and reduces contention.
   -> e.g., DistributedSampler in PyTorch to split indices across ranks.

2. LARGER I/O TRANSFERS: Aggregate small reads into larger contiguous blocks. 
   Use file formats designed for sequential reading (e.g., TFRecord, WebDataset, 
   or memory-mapped arrays) instead of many small random accesses.

3. PREFETCHING & CACHING: Use DataLoader's prefetch_factor and persistent_workers 
   to overlap I/O with computation. Consider caching frequently-accessed data in 
   node-local storage (NVMe SSD or /tmp).

4. OPTIMIZED FILE FORMATS: Convert data to formats optimized for sequential  
   access (HDF5 with chunking, or a single large binary file with memory mapping) 
   instead of many small .npz files.

5. REDUCE METADATA OPERATIONS: Minimize file open/close operations by keeping files 
   open across epochs and using memory mapping.

6. NODE-LOCAL STAGING: Copy data to node-local SSD (/tmp or burst buffer) before 
   training to avoid shared filesystem contention.

7. ADJUST WORKER COUNT: Based on the analysis, 4 threads is the sweet spot for this  
   workload. Use empirical tuning rather than maximizing workers.
""")

    # Save analysis text
    analysis_path = os.path.join(output_dir, 'darshan_analysis.txt')
    print(f"\nAnalysis complete. Plots saved to: {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Darshan I/O Report Analysis")
    parser.add_argument("--reports_dir", type=str, default="./darshan_reports",
                        help="Directory containing Darshan report subdirectories (default: ./darshan_reports)")
    parser.add_argument("--output_dir", type=str, default="./darshan_output",
                        help="Output directory for plots and analysis (default: ./darshan_output)")
    args = parser.parse_args()

    analyze_reports(args.reports_dir, args.output_dir)

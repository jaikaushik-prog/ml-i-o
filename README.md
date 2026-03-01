# PyTorch DataLoader Microbenchmark & Darshan I/O Analysis

**CERN-HSF GSoC 2026 — Technical Warm-Up Exercise**  
*Characterizing I/O Performance for ML Data Loaders at Scale Using Darshan*

---

## Project Structure

```
ml_inp/
├── generate_dataset.py      # Phase 1: Synthetic dataset generation
├── benchmark.py             # Phase 2-3: DataLoader benchmark
├── darshan_analysis.py      # Phase 4: Darshan report analysis
├── report.md                # Final 2-page report
├── benchmark_results.json   # Benchmark timing results
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── darshan_reports/         # Provided Darshan HTML reports
│   ├── 1/run_1_ranks.html
│   ├── 2/run_2_ranks.html
│   ├── 4/run_4_ranks.html
│   ├── 8/run_8_ranks.html
│   └── 32/run_32_ranks.html
├── synthetic_data/          # Generated dataset (gitignored)
│   ├── samples/             # Individual .npy sample files
│   └── labels.npy           # All labels
└── darshan_output/          # Analysis plots
```

## Setup

### Prerequisites
- Python 3.8+
- PyTorch 1.10+
- NumPy, Matplotlib

### Installation

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

## Running

### Step 1: Generate Dataset
```bash
python generate_dataset.py --output_dir ./synthetic_data --num_samples 5000 --sample_shape 3 64 64
```

### Step 2: Run DataLoader Benchmark
```bash
python benchmark.py --data_dir ./synthetic_data --batch_size 64 --num_workers 1 2 4 8
```

### Step 3: Darshan I/O Analysis
```bash
python darshan_analysis.py --reports_dir ./darshan_reports --output_dir ./darshan_output
```

## Results Summary

### Benchmark (local, CPU)
| Workers | Time (s) | Throughput | Efficiency |
|---------|----------|------------|------------|
| 1       | 3.63     | 1,377 s/s  | 100%       |
| 2       | 4.43     | 1,129 s/s  | 41%        |
| 4       | 9.30     | 538 s/s    | 9.8%       |
| 8       | 17.11    | 292 s/s    | 2.7%       |

### Darshan (LCRC HPC)
| Threads | I/O Bandwidth | Efficiency |
|---------|---------------|------------|
| 1       | 126.6 MiB/s   | 100%       |
| 4       | 507.6 MiB/s   | 29.1%      |
| 32      | 473.5 MiB/s   | 3.3%       |

## Author
Jai — GSoC 2026 Applicant

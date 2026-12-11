# Exploring the Roofline Model

## Project Description

This project investigates the performance of matrix-vector multiplication and matrix-matrix multiplication using NumPy.

Both operations are tested with float32 and float64 data types. The benchmark measures execution time, effective GFLOP/s, and estimated effective memory bandwidth for different matrix sizes.

## Files

- `benchmark.py`: Implements and benchmarks matrix-vector and matrix-matrix multiplication.
- `plot_results.py`: Generates performance plots from the benchmark results.
- `benchmark_results.csv`: Stores the measured benchmark results.
- `execution_time.png`: Shows execution time for different matrix sizes.
- `performance.png`: Shows computational performance in GFLOP/s.
- `bandwidth.png`: Shows estimated effective bandwidth in GB/s.

## Requirements

- Python
- NumPy
- Matplotlib

Install the required libraries:

```bash
pip install numpy matplotlib
```

## How to Run

First, run the benchmark:

```bash
python benchmark.py
```

This generates `benchmark_results.csv`.

Then, generate the plots:

```bash
python plot_results.py
```

This generates the three performance plots.

## Data Types and Matrix Sizes

The experiments use float32 and float64 data types with matrix sizes:

128, 256, 512, 1024, and 2048.

## Performance Metrics

The benchmark records:

- Execution time in seconds.
- Computational performance in GFLOP/s.
- Estimated effective bandwidth in GB/s.

The bandwidth values are estimates based on theoretical data-transfer assumptions and measured execution times.
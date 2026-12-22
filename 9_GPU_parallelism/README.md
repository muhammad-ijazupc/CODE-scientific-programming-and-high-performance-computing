# GPU Parallelism Homework

## Overview

This project compares NumPy CPU and CuPy GPU implementations for numerical comparison of two one-dimensional arrays.

Three metrics are calculated:

- Mean absolute difference
- Maximum absolute difference
- Relative Euclidean difference

## Requirements

- Python 3
- NumPy
- CuPy
- NVIDIA GPU with CUDA support

## Execution Environment

The experiments were performed using Google Colab with an NVIDIA Tesla T4 GPU.

## Implementation

Both NumPy and CuPy implementations use the same input data and numerical precision.

Random input data is generated using NumPy with a fixed random seed (42).

## Experiments

The experiments include:

1. CPU and GPU result verification.
2. Float32 and float64 compute-only benchmarks.
3. Float32 and float64 end-to-end benchmarks, including data transfers.
4. Comparison of explicit intermediate arrays and direct expressions.

GPU timings include synchronization to ensure accurate measurements. Median execution times are used.

## Reproducibility

1. Open `GPU_Parallelism_Homework.ipynb` in Google Colab.
2. Select a GPU runtime.
3. Run the notebook cells in order.
4. Check that NumPy and CuPy results are equivalent.
5. Review the benchmark results.

The random seed is fixed at 42 to make the experiments reproducible.

## Files

- `GPU_Parallelism_Homework.ipynb`: Complete experimental notebook.
- `gpu_parallelism_homework.py`: Python source code exported from the notebook.
- `CODE_Programming_9_GPU_parallelism.py`: Original course starter file.


CUDA k-Nearest Neighbors (kNN)
========

A small, focused implementation of k-nearest neighbors accelerated with CUDA.

This repository contains CUDA code and a tiny wrapper to build and run a high-performance k-NN pipeline on NVIDIA GPUs.

Highlights
- Fast, GPU-accelerated k-NN core implemented in CUDA (`pipe.cu`).
- Helper scripts for generating test data (`generate_data.py`).
- Optional R wrapper (`wrapper.R`) and a shared library (`libpipe.so`) built by the included `Makefile`.

Requirements
- NVIDIA GPU with CUDA toolkit (nvcc) installed.
- Python 3 for helper scripts (optional).
- R if you plan to use `wrapper.R`.

Quick build

1. Build the project using the provided Makefile:

	 make

This will compile the CUDA sources and produce the shared library used by the wrappers.

Quick usage

- Generate small test data (example):

	python3 generate_data.py

- Run demos or call into the produced `libpipe.so` from the provided `wrapper.R` or your own code.

Files of interest
- `pipe.cu` — CUDA k-NN implementation.
- `generate_data.py` — simple data generator for tests/benchmarks (optional).
- `Makefile` — build rules for compiling the CUDA code and producing `libpipe.so`.
- `wrapper.R` — minimal R wrapper that demonstrates calling the shared library (optional).

## CUDA features

`pipe.cu` uses several CUDA techniques to maximize throughput and overlap compute with data transfer:

- Double-buffered streams: two host-device copy streams and two compute streams are used to pipeline candidate-batch transfers with kernel/cuBLAS work.
- CUDA events & stream synchronization: events are recorded after copies and `cudaStreamWaitEvent` / `cudaStreamSynchronize` are used to coordinate stages safely.
- cuBLAS on streams: the cuBLAS handle is set to the compute stream (`cublasSetStream_v2`) so GEMM calls are enqueued on the intended stream and can overlap other work.
- Shared-memory reductions: `norms_kernel` uses `__shared__` memory and a tree reduction for fast per-row norm calculation.
- Constant memory for sentinel values: `DEVICE_INF` is stored in device constant memory to reduce repeated global loads for sentinel values.
- Local top-k merging: each batch computes a local top-k which is merged into a global top-k buffer.

### Performance notes & suggested improvements

- Implement inference algorithm
- Add support for batching queries similar to candidate batching
- Use pinned (page-locked) host memory (`cudaHostAlloc`) for faster async transfers and to avoid implicit staging copies.
- Profile with Nsight Systems / Nsight Compute to tune the transfer/compute balance and choose good `BATCH_M` / `BATCH_N` values.
- For large `K`, avoid large on-stack arrays for top-k (currently `K_MAX` local arrays); consider shared memory or small per-thread heaps to reduce register/stack pressure.
- Add benchmark scripts comparing GPU vs CPU implementations (e.g., `benchmarks/`).
- Add comparisons with state-of-the-art GPU k-NN implementations and document results.

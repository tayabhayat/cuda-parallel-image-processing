# CUDA Parallel Image Processing Pipeline

![CUDA](https://img.shields.io/badge/CUDA-GPU%20Computing-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-00599C?style=for-the-badge&logo=cplusplus&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

## Overview

A GPU-accelerated image processing pipeline developed as a Parallel and Distributed Computing (PDC) project.

The project investigates how CUDA-based parallel computing and memory optimization techniques improve image processing performance compared to sequential CPU execution.

The optimized implementation achieves up to **61.22× end-to-end speedup** over the sequential CPU implementation in the recorded benchmarks.

## Image Processing Pipeline

```mermaid
flowchart LR
    A[RGB Image] --> B[Grayscale Conversion]
    B --> C[Gaussian Blur]
    C --> D[Sobel Edge Detection]
    D --> E[Output Image]

```
## Image Processing Demo

The following images demonstrate the actual output of the CUDA image processing pipeline.

![CUDA Image Processing Demo](assets/pipeline_demo.png)

| Original RGB | Grayscale |
|---|---|
| ![Original](assets/original.png) | ![Grayscale](assets/grayscale.png) |

| Gaussian Blur | Sobel Edge Detection |
|---|---|
| ![Gaussian Blur](assets/gaussian_blur.png) | ![Sobel](assets/sobel_edges.png) |

All processed images are generated using the project's CUDA implementation.

## Implementations

| Version | Implementation | Optimization |
|---|---|---|
| V0 | Sequential CPU | Baseline |
| V1 | Naive GPU | CUDA parallel kernels |
| V2 | Optimized GPU | Shared and constant memory |
| V3 | Concurrent GPU | Pinned memory and CUDA streams |

## Key Features

- RGB to grayscale conversion
- 3×3 Gaussian blur
- Sobel edge detection
- GPU-accelerated batch processing
- Shared memory tiling
- Constant memory optimization
- Pinned host memory
- Four concurrent CUDA streams
- CPU and GPU performance benchmarking
- CUDA thread block size analysis
- CSV-based performance reporting

## Performance Results

The following results were recorded with a batch size of 16 images.

| Resolution | Naive GPU | Tiled GPU | CUDA Streams |
|---|---:|---:|---:|
| 512 × 512 | 11.06× | 5.36× | 48.17× |
| 1920 × 1080 | 18.17× | 17.93× | 61.22× |
| 3840 × 2160 | 15.37× | 15.25× | 49.14× |

All speedups are relative to sequential CPU execution.

### End-to-End Speedup

![Performance comparison](assets/speedup.png)

### CUDA Block Size Analysis

| Block Size | Kernel Time per Image |
|---|---:|
| 16 × 16 | 0.18690 ms |
| 8 × 8 | 0.20663 ms |
| 32 × 8 | 0.25658 ms |

The 16 × 16 configuration achieved the lowest kernel execution time among the tested configurations.

![Block size comparison](assets/blocksize.png)

## Repository Structure

```text
CUDA-Parallel-Image-Processing/
├── CUDA_Image_Processing.ipynb
├── results.csv
├── blocksize.csv
├── assets/
│   ├── speedup.png
│   └── blocksize.png
└── README.md
```

## Technologies Used

- NVIDIA CUDA
- C++17
- Python
- Pandas
- Matplotlib
- Jupyter Notebook
- Google Colab

## How to Run

### Using Google Colab

1. Download `CUDA_Image_Processing.ipynb` from this repository.
2. Open [Google Colab](https://colab.research.google.com/).
3. Upload the notebook.
4. Navigate to Runtime → Change runtime type.
5. Select an NVIDIA GPU runtime.
6. Run all notebook cells.

### Compilation

```bash
nvcc -O3 -std=c++17 -arch=native pipeline.cu -o pipeline
```

### Quick Benchmark

```bash
./pipeline quick
```

### Full Benchmark

```bash
./pipeline
```

## Generated Results

- `results.csv` — execution time, throughput, speedup and memory transfer statistics.
- `blocksize.csv` — CUDA thread block size performance comparison.

## Key Findings

- GPU parallelization significantly reduces end-to-end execution time.
- Concurrent CUDA streams achieved the highest speedup across the recorded benchmark configurations.
- Memory transfers represent a major performance bottleneck in blocking GPU implementations.
- Shared memory optimization alone does not guarantee improved end-to-end performance.
- Pinned memory and concurrent streams improve overall processing throughput in the tested pipeline.

Performance may vary depending on GPU hardware, runtime environment and workload.

## Conclusion

This project demonstrates the practical application of parallel computing, GPU architecture and CUDA memory optimization techniques to computationally intensive image processing workloads.

Developed as an academic Parallel and Distributed Computing project.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tayabhayat/cuda-parallel-image-processing/blob/main/PDC_Proejct_File.ipynb)

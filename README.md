# Comparative Analysis of Compute Kernels vs. Standard Libraries for Real-Time Rendering

# Overview

This study investigates the performance trade-offs between two paradigms of coding real-time ray tracing: High-Level Vectorized Libraries vs. Custom Compute Kernels.
While frameworks like PyTorch are excellent for rapid prototyping, they frequently encounter "memory bandwidth bottlenecks" in iterative simulation tasks. This occurs because intermediate data must be read from and written back to global memory between every vector operation. To address this, we implemented a Whitted-style Path Tracer using two distinct approaches to quantify the performance gap.

# Methodology

We built and benchmarked three implementations of the same ray tracing logic:
- Standard Library (Baseline): A vectorized implementation using PyTorch on the CPU.
- Custom Kernel (Fused): A high-performance implementation using Taichi Lang on the GPU, leveraging "kernel fusion" to keep data in registers.
- Memory Layout Experiment: Inspired by GPU Computing for Molecular Dynamics, we investigated whether changing the memory layout from Array of Structures (AoS) to Structure of Arrays (SoA) would improve throughput via memory coalescing.

# Results

- The Speedup: The massive 1600x gain is primarily attributed to Kernel Fusion. By fusing the ray generation, intersection, and shading steps into a single kernel, we maintain "register locality," drastically reducing the memory traffic that bottlenecks the library approach.
- AoS vs. SoA: Contrary to Molecular Dynamics simulations (where SoA is superior), our analysis suggests that Ray Tracing favors Array of Structures (AoS).
- Reasoning: Rendering requires simultaneous access to Red, Green, and Blue channels for pixel accumulation. The SoA layout scattered these values across different memory banks, forcing the memory controller to jump too frequently, whereas AoS allowed for efficient cache line utilization.

# Run this Program

- Create a virtual environment: python -m venv venv
- Activate the virtual environment: Windows: .\venv\Scripts\activate | macOS/Linux: source venv/bin/activate
- Install dependencies: pip install taichi numpy matplotlib torch 
- Run the Benchmark: python master_benchmark.py

Execute the master benchmark script to run all three implementations (PyTorch, Taichi AoS, Taichi SoA) and generate the performance report. The script will output the FPS comparison to the console and save the rendered images (e.g., S2_pytorch.png, S2_aos.png) to the local directory for visual verification.

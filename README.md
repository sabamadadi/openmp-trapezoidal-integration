# Parallel Trapezoidal Rule Integration with OpenMP

[![C](https://img.shields.io/badge/Language-C-blue.svg)](https://en.wikipedia.org/wiki/C_(programming_language))
[![OpenMP](https://img.shields.io/badge/Parallel-OpenMP-purple.svg)](https://www.openmp.org/)

## Abstract

This project implements the **composite trapezoidal rule** for the definite integral of $$f(x) = \sin(x)$$ over the interval $$[0, \pi]$$. The exact analytical solution is:

$$
I = \int_{0}^{\pi} \sin(x) \, dx = 2
$$

The implementation includes a **serial baseline** for correctness verification and a **parallel version** using **OpenMP** to distribute the computational loop across multiple threads. Various techniques for handling data races and synchronization are explored, including:

- **Reduction**: Automatic aggregation using OpenMP's reduction clause.
- **Local Summation**: Per-thread private sums merged once in a critical section.
- **Critical Section**: Serializing updates inside a critical block (intentionally slow).
- **Race Condition**: An intentionally incorrect version to demonstrate nondeterministic errors.

The project analyzes numerical accuracy, parallel efficiency, scheduling policies, and the impact of synchronization overhead on performance.

## Mathematical Formulation

The composite trapezoidal rule divides the integration interval $$[a, b]$$ into $$n$$ equal subintervals of length $$h = (b-a)/n$$. The approximation is given by:

$$
I_n = h \left[ \frac{f(x_0)}{2} + \sum_{i=1}^{n-1} f(x_i) + \frac{f(x_n)}{2} \right]
$$

Where $$x_i = a + i \cdot h$$ and $$f(x) = \sin(x)$$. The error of this method is of order $$\mathcal{O}(n^{-2})$$.

## Parallelization Strategy

The main computational workload lies in the summation of interior points. Since each iteration is independent, the loop can be safely parallelized. We compare four different OpenMP approaches:

1. **Serial Mode**: Pure sequential execution for baseline timing and correctness.
2. **Reduction Mode**: Uses the `#pragma omp parallel for reduction(+:sum)` clause. It is the recommended, most efficient, and correct method.
3. **Local Summation Mode**: Each thread maintains a private local sum. After the parallel loop, a single critical section merges all local sums into the global result.
4. **Critical Mode**: Every single iteration updates a shared global variable inside an `#pragma omp critical` block. This is **correct but intentionally slow** to demonstrate synchronization overhead.
5. **Race Mode**: Updates a shared global variable without any synchronization. This is **intentionally incorrect** and demonstrates floating-point errors caused by data races.

## Implementation Details

*   **Language & Library:** Written in **C** with the **OpenMP** API for shared-memory parallelism.
*   **Scheduling Policies:** Tests four OpenMP loop schedules (`static`, `static,1`, `dynamic, chunk=64`, `guided, chunk=64`) to analyze load balancing.
*   **Timing:** Execution times are measured using `omp_get_wtime()`. Each experiment runs with warm-up repetitions to reduce cold-start effects, and the minimum of multiple timed runs is reported.
*   **Numerical Stability:** The order of summation in parallel modes differs from serial mode, leading to tiny differences in floating-point rounding, which are analyzed.

## Quick Start

### Prerequisites
*   **C Compiler** with OpenMP support (e.g., `gcc`)
*   **Python 3** with `matplotlib` and `pandas` (for plotting)

### Compilation
Compile the program using the included `Makefile` or manually with `gcc`:

```bash
make
```

Manual compilation command (requires OpenMP flag):
```bash
gcc -O3 -std=c11 -fopenmp -Wall -Wextra trapezoid_openmp.c -o trapezoid_openmp -lm
```

### Running Experiments
Run the full test suite to generate CSV results:

```bash
python3 run_experiments.py --exe ./trapezoid_openmp --profile standard
```

### Generating Plots
After generating the CSV files, produce the analysis plots:

```bash
python3 plot_results.py --results-dir results --figures-dir figures
```

## Experimental Results and Analysis

All experiments were conducted on a system with 16 logical processors. The problem sizes $$n$$ ranged from $$10^4$$ to $$5 \times 10^7$$, and thread counts $$P$$ ranged from 1 to 16.

### 1. Numerical Accuracy

<div align="center">
  <img src="figures/accuracy.png" alt="Numerical accuracy" width="80%">
  <br>
  <em>Figure 1: Absolute error of the trapezoidal rule versus number of subintervals.</em>
</div>

**Analysis:**
As shown in Figure 1, the absolute error decreases quadratically with increasing $$n$$. The error drops from approximately $$10^{-6}$$ at $$n=10^3$$ to roughly $$10^{-12}$$ at $$n=10^6$$. This confirms the theoretical $$\mathcal{O}(n^{-2})$$ error bound.

### 2. Serial vs. Parallel Agreement

<div align="center">
  <img src="figures/serial_parallel_difference.png" alt="Serial Parallel Agreement" width="80%">
  <br>
  <em>Figure 2: Absolute difference between serial and parallel approximations.</em>
</div>

**Analysis:**
Figure 2 shows that the agreement between the serial and parallel (reduction) implementations is excellent. The differences remain within the range of $$10^{-16}$$ to $$10^{-14}$$. These deviations are due to non-associative floating-point summation ordering, not algorithmic errors.

### 3. Execution Time and Runtime Scaling

<div align="center">
  <img src="figures/runtime.png" alt="Runtime vs Threads" width="80%">
  <br>
  <em>Figure 3: Minimum elapsed time versus thread count for three problem sizes.</em>
</div>

**Analysis:**
For large problem sizes (e.g., $$n = 50,000,000$$), the execution time drops significantly from ~1.43 seconds with 1 thread to ~0.07 seconds with 16 threads. For smaller sizes (e.g., $$n = 1,000,000$$), the parallel overhead dominates, and time reductions are less pronounced.

### 4. Speedup Analysis

<div align="center">
  <img src="figures/speedup.png" alt="Speedup" width="80%">
  <br>
  <em>Figure 4: Speedup versus thread count for different problem sizes.</em>
</div>

**Analysis:**
For $$n = 50,000,000$$, near-linear speedup is observed up to 8 threads, achieving almost **superlinear speedup** (Speedup > 16) at 16 threads. This is likely due to improved cache locality or reduced scheduling noise. However, such superlinear results should be interpreted cautiously due to system noise and environmental factors.

### 5. Parallel Efficiency

<div align="center">
  <img src="figures/efficiency.png" alt="Efficiency" width="80%">
  <br>
  <em>Figure 5: Parallel efficiency versus thread count.</em>
</div>

**Analysis:**
Efficiency is high for large problem sizes, remaining near or above 100% for $$n=50,000,000$$. However, for small problems ($$n=1,000,000$$), efficiency drops significantly as thread count increases (down to ~58% at 16 threads), indicating that synchronization and thread creation overhead become dominant.

### 6. Synchronization Strategy Comparison

<div align="center">
  <img src="figures/synchronization_methods.png" alt="Synchronization Comparison" width="80%">
  <br>
  <em>Figure 6: Comparison of synchronization strategies (n=300,000).</em>
</div>

**Analysis:**
Figure 6 highlights the critical impact of synchronization methods:
- **Local Summation:** The fastest strategy, as it only enters the critical section once per thread.
- **Reduction:** Competitive but slightly slower than local summation for this specific test.
- **Critical per iteration:** Extremely slow (up to ~0.1 seconds at 16 threads) because it serializes nearly the entire loop.

### 7. Scheduling Policy Comparison

<div align="center">
  <img src="figures/schedules.png" alt="Scheduling Comparison" width="80%">
  <br>
  <em>Figure 7: Comparison of OpenMP scheduling policies (n=20,000,000).</em>
</div>

**Analysis:**
Since the computational cost per iteration is constant, `static` scheduling is theoretically ideal. However, in this specific environment (WSL2 with system noise), dynamic and guided schedules occasionally performed better. The `static,1` schedule (chunk size of 1) performed the worst due to increased overhead and cache misses.

### 8. Effect of Race Condition

<div align="center">
  <img src="figures/race_condition_error.png" alt="Race Condition Error" width="80%">
  <br>
  <em>Figure 8: Effect of race condition on correctness across 10 independent trials.</em>
</div>

**Analysis:**
The intentionally incorrect "race" version produces massively erroneous results (errors around $$10^{-1}$$) that vary randomly between trials. The correct implementations (`reduction`, `local`, `critical`) consistently maintain machine-precision errors of about $$10^{-12}$$. This experiment clearly demonstrates why synchronization is mandatory for shared mutable data.

## Scalability and Overhead Discussion

The program demonstrates excellent **strong scaling** for large problem sizes. The work is evenly distributed across threads. However, for small problem sizes, the overhead of spawning threads and synchronization dominates the execution time.

**OpenMP 1-Thread Overhead:**
Comparing pure serial C code against OpenMP code with 1 thread shows an overhead ratio. For smaller $$n$$ (e.g., $$n=10^6$$), the OpenMP implementation is roughly 2.27 times slower than pure serial due to runtime initialization. For larger $$n$$ ($$n=50 \times 10^6$$), the ratio drops to 0.87, indicating that the 1-thread OpenMP version benefits from compiler optimizations or system caching.

## License

Distributed under the MIT License. See `LICENSE` for details.

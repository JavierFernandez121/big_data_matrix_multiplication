# Assignment 4 — Distributed Matrix Multiplication

## Overview

This assignment compares three versions of dense matrix multiplication that
run **the same C kernel** (the blocked method of Assignment 2, block 64):

| Version | How the work is split | Memory model |
|---|---|---|
| Sequential | one thread | one process |
| Parallel | OpenMP threads, each computes whole row-blocks of C | shared memory, one process |
| Distributed | Dask tasks, each computes one tile of C | separate worker processes that exchange data by messages |

Assignment 3 (parallel multiplication) was not submitted, so the OpenMP
version is included here as the shared-memory reference that the distributed
version is compared with.

The questions are: how much faster does the distributed version get with
more workers (strong scaling, n fixed), what does distributing cost compared
with shared-memory parallelism, and where does that cost come from (data
transfer, coordination, memory)?

**Important limitation:** no access to a real cluster was available. The
Dask cluster is a `LocalCluster` on **one laptop**: every worker is a separate
process with its own memory, and workers talk to each other through TCP on
`localhost`. The data really is serialised and sent between processes, but no
physical network is involved, so network latency and bandwidth between
machines are **not** measured.

## Method

### Distributed algorithm (`src/distmm.py`)

- **Partitioning:** A, B and C are cut into a g × g grid of tiles (g = 4 in
  the main experiment; tiles are as equal as possible when g does not divide
  n). Tile C[i][j] = Σₖ A[i][k] · B[k][j].
- **Placement:** the client sends (`scatter`) the 2g² input tiles to the
  workers, spread over them by Dask. One task is submitted per output tile;
  it receives the g tiles of row i of A and the g tiles of column j of B. The
  Dask scheduler chooses the worker and moves the tiles that worker does not
  hold from other workers.
- **Computation:** each task calls the C kernel (`block_matmul_add`) g times,
  accumulating into its output tile.
- **Result:** the client gathers the g² output tiles and assembles C.
- **One process and one thread per worker** (`threads_per_worker=1`, and
  `OMP/MKL/OPENBLAS_NUM_THREADS=1`), so "w workers" means w cores' worth of
  work, as "p threads" does for OpenMP.

All three versions call the same compiled library (`c/blockkernel.c`,
`gcc -O2 -fopenmp -shared`) through `ctypes`; NumPy arrays are only used as
memory buffers, never to multiply (NumPy is only the reference in the
tests).

### Timing

| Version | Timed region (`time_s`) |
|---|---|
| Sequential, parallel | zeroing C + multiplication (as in Assignment 2) |
| Distributed | end to end: partition + scatter + compute + collect |

The four distributed phases run one after the other (the client waits for
each), so they add up to the end-to-end time:

- **partition:** cutting A and B into tiles in the client;
- **scatter:** sending the input tiles from the client to the workers;
- **compute:** running the g² tasks, including tile transfers between workers;
- **collect:** gathering the output tiles and assembling C.

Also recorded from Dask: the total time the tasks spent in the kernel and
receiving tiles (summed over workers, so it overlaps in time and is not added
to the phases), the bytes moved between workers (worker transfer logs), the
start-up time of the cluster (`setup_s`, **not** included in `time_s`, since a
cluster is normally started once and reused), and the peak memory of every
worker process. A new cluster is started for every (n, workers, grid)
configuration.

### Experimental setup

| Component | Configuration |
|---|---|
| CPU | 13th Gen Intel Core i5-1335U — hybrid: 2 performance + 8 efficient cores (10 physical), 12 threads, 12 MB L3 cache |
| RAM | 16 GB |
| OS | Windows 11 (10.0.26200) |
| Compiler | GCC 16.2.0 (MinGW-w64, WinLibs), `-O2 -fopenmp -shared` |
| Python | 3.12.3, NumPy 2.2.6, Dask / distributed 2026.11.0 |
| Cluster | Dask `LocalCluster`, `processes=True`, 1 thread per worker, TCP on localhost |

**Protocol:** the same input matrices as Assignments 1 and 2
(`data/generate_matrices.py`, seed 42, values in [0, 1)); n = 1000, 2000,
3000; 1, 2, 4, 6, 8 threads or workers; 1 warm-up run (excluded) + 5 measured
runs per configuration; median and interquartile range (IQR). Speedup =
sequential median / median; efficiency = speedup / (threads or workers).
**Budget, declared before running:** 120 s per multiplication (n³ prediction
from the previous size; no configuration reached it). The environment is saved in `results/raw/env_*.txt`.

## Correctness

`tests/test_distmm.py` compares every version with NumPy using
|x − y| ≤ atol + rtol·|y| (rtol = 1e-9, atol = 1e-12): a hand-computed 2×2
case (also checked for exact values), n = 1, 63, 64, 101, 257 and a case with
negative values; OpenMP with 1, 2, 3 and 8 threads (C filled with NaN first);
Dask with 3 workers and grids 1, 2, 3 and 5, so uneven tiles and more tasks
than workers are tested: 59 checks, all pass.

In the benchmark every run is also compared with the sequential result: the
maximum relative difference is **0 for all 216 runs**, and the checksum at
n = 1000, 2000, 3000 equals the one of Assignment 2. The results are
bit-identical because every version adds the products of each element of C in
the same order (increasing k), only distributed differently.

## Results

Median time (s) of 5 runs (summary in `results/summary_scaling.csv`):

| n | sequential | threads / workers | 1 | 2 | 4 | 6 | 8 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1000 | 0.990 | parallel | 0.980 | 0.523 | 0.288 | 0.220 | 0.160 |
| | | distributed | 1.212 | 0.716 | 0.505 | 0.467 | 0.664 |
| 2000 | 9.10 | parallel | 9.08 | 5.00 | 2.51 | 1.88 | 1.32 |
| | | distributed | 9.53 | 5.29 | 3.02 | 2.87 | 2.29 |
| 3000 | 29.1 | parallel | 29.4 | 16.1 | 8.48 | 5.63 | 4.52 |
| | | distributed | 28.6 | 15.5 | 9.61 | 7.42 | 5.77 |

![Time vs threads/workers](results/figures/time_vs_resources.png)

![Speedup and efficiency](results/figures/speedup_efficiency.png)

**Speedup with 8 threads / workers:**

| n | parallel | distributed | distributed / parallel time |
|---:|---:|---:|---:|
| 1000 | 6.18 | 1.49 | 4.1 × slower |
| 2000 | 6.88 | 3.98 | 1.7 × slower |
| 3000 | 6.45 | 5.05 | 1.3 × slower |

- **OpenMP scales well at every size:** 6.2–6.9 × with 8 threads (efficiency
  0.77–0.86). It does not reach 8 because the cores share the L3 cache and
  memory bandwidth, and 6 of the 8 threads must run on efficient cores.
- **The distributed version only pays off for large matrices.** At n = 1000
  the best speedup is 2.1 (6 workers) and 8 workers are slower than 6; at
  n = 3000 it reaches 5.05 with 8 workers. Its overhead is roughly constant
  per run (tens to hundreds of milliseconds) while the work grows as n³, so
  its relative cost falls as n grows.
- **With 1 worker** the distributed version costs 22 % more than the
  sequential one at n = 1000, 5 % more at n = 2000, and the same within noise
  at n = 3000 (−2 %, IQR 2.9 %).

### Where the distributed time goes

![Distributed phases](results/figures/distributed_phases.png)

| n = 3000, workers | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| scatter (s) | 0.52 | 0.42 | 0.49 | 0.49 | 0.58 |
| compute (s) | 27.5 | 14.8 | 8.42 | 6.47 | 4.73 |
| collect (s) | 0.36 | 0.30 | 0.32 | 0.24 | 0.30 |
| kernel time summed over tasks (s) | 27.4 | 29.3 | 33.0 | 33.0 | 35.2 |
| tile-receive time summed over tasks (s) | 0 | 0.15 | 1.63 | 3.74 | 3.26 |
| data moved between workers (MB) | 0 | 72 | 216 | 351 | 288 |
| cluster start-up, not in time (s) | 2.8 | 2.6 | 4.5 | 3.3 | 3.6 |

- **Scatter and collect** cost about 0.8–0.9 s at n = 3000 whatever the
  number of workers: they move the 144 MB of A and B and the 72 MB of C
  through the client, and they do not get faster with more workers. At
  n = 1000 they are 0.1–0.16 s, a large part of the 0.47–0.66 s total.
- **Compute** dominates and scales, but less than ideally for two reasons.
  (1) The kernel itself becomes slower when more cores are busy: the total
  kernel time grows from 27.4 s (1 worker) to 35.2 s (8 workers), +28 %
  (shared cache and memory bandwidth, efficient cores — the same effect limits
  OpenMP). (2) **Load imbalance:** 16 tasks on 4, 6 and 8 workers need 4, 3
  and 2 rounds; the compute times at n = 3000 (8.42, 6.47, 4.73 s) follow that
  4 : 3 : 2 ratio closely, which is why 6 workers gain little over 4,
  especially at n = 2000 (3.02 → 2.87 s).
- **Data movement between workers** grows with the number of workers: one
  worker holds every tile (0 MB), while 6 workers move 351 MB at n = 3000,
  2.4 times the size of A and B, because each task needs a whole row of A
  tiles and a whole column of B tiles. Receiving tiles took up to 3.7 s
  summed over workers, partly overlapped with computation.
- **Cluster start-up** (2.5–4.5 s) is longer than the whole multiplication
  at n = 1000 and 2000 with several workers; it is only worth it if the
  cluster is reused for many operations.

### Memory

![Transfer and memory](results/figures/transfer_memory.png)

The sum of the peak memory of the workers grows with the number of workers:
at n = 3000, 293 MB with 1 worker and 1.10 GB with 8, while A, B and C
together are 216 MB. Each worker is a separate Python process with its own
fixed cost (about 80 MB per worker even at n = 1000, where its share of the
data is only a few MB) and keeps copies of the tiles it received, so the same
data is stored several times. The OpenMP version shares one copy of
A, B and C between all threads. The client process additionally keeps the
full A, B and C (the lifetime peak of the client was 686 MB at n = 3000,
including the reference result kept for checking).

### Tile grid (granularity)

n = 2000, 4 workers (`results/summary_grid.csv`):

| Grid | Tasks | Median time (s) | IQR | Data moved (MB) |
|---|---:|---:|---:|---:|
| 2 × 2 | 4 | 2.48 | 72 % | 64 |
| 4 × 4 | 16 | 3.16 | 1 % | 96 |
| 8 × 8 | 64 | 3.45 | 7 % | 120 |

![Grid](results/figures/grid.png)

Finer grids move more data and need more task coordination: 8 × 8 is 9 %
slower than 4 × 4 and moves 25 % more data. The 2 × 2 grid has the lowest
median but its runs were bimodal (three runs at 2.5–3.2 s and two at
1.3–1.4 s); with only 4 tasks for 4 workers its time depends on which cores
the workers land on, so this result is not stable enough to choose it. The
grid g = 4 was fixed before the experiment and was not changed.

## Limitations

- **Single machine:** the "distributed" workers are processes on one laptop.
  Real inter-node network costs (latency, bandwidth of a LAN), node failures
  and remote scheduling are not measured; on a real cluster the transfer
  phases would be slower, and each node would have its own cache and memory
  bandwidth, so the compute phase could scale better.
- Hybrid CPU (2 performance + 8 efficient cores): which core runs a worker or
  thread changes its speed; this explains part of the variability (e.g. the
  2 × 2 grid).
- One tile grid (4 × 4) in the scaling experiment; the best grid depends on
  n and on the number of workers.
- Sizes up to n = 3000 (≈ 30 s sequential); larger sizes would reduce the
  relative overhead further.
- The memory of the client is a lifetime peak, so it is not a per-run value.

## Conclusions

1. Distributing the multiplication works and gives exactly the same result,
   but on one machine it is always slower than shared-memory OpenMP with the
   same number of cores: 1.3 × at n = 3000 and 4.1 × at n = 1000 (8 cores).
2. The overhead of distribution — sending tiles through the client, moving
   tiles between workers, coordinating tasks and starting the cluster — is
   almost independent of n, so the distributed version is only worth it for
   large matrices: its speedup with 8 workers grows from 1.5 at n = 1000 to
   5.05 at n = 3000.
3. Scalability is limited by the shared hardware (the kernel is 28 % slower
   with 8 busy workers), by load imbalance between tasks and workers, and by
   data movement that grows with the number of workers.
4. Distribution multiplies memory use (1.10 GB over 8 workers for 216 MB of
   data at n = 3000); its real advantage, not visible on one laptop, is that it
   can use the memory and cores of several machines when one is not enough.

## How to reproduce

From the **repository root** (requirements: `pip install -r requirements.txt`,
GCC with OpenMP; the library is compiled automatically):

```bash
python assignment4/tests/test_distmm.py         # 59 correctness checks
python assignment4/benchmarks/run_benchmark.py  # all experiments (~35 min)
python assignment4/analysis/analyze.py          # tables and figures
```

Quick check with fewer runs:
`python assignment4/benchmarks/run_benchmark.py --sizes 1000 --workers 1 2 --reps 2`.
On Windows, allow Python through the firewall if asked (the workers only use
localhost).

## Project structure

```text
assignment4/
├── data/generate_matrices.py      inputs (copied from Assignment 1)
├── c/blockkernel.c                C kernel: tile, sequential and OpenMP functions
├── src/distmm.py                  ctypes wrapper + Dask distributed version
├── tests/test_distmm.py           59 correctness checks
├── benchmarks/run_benchmark.py    benchmark driver
├── analysis/analyze.py            summaries and figures
└── results/
    ├── raw/                       every run (CSV) + environment
    ├── summary_scaling.csv        medians, IQR, speedup, phases, transfer, memory
    ├── summary_grid.csv           tile-grid experiment
    └── figures/                   figures shown above
```

## Use of AI

Claude (Anthropic) was used as an assistant to design the experiments, write
and review the code of the kernel, the distributed implementation, the tests,
the benchmark and analysis scripts, and draft this README and the report. The
experiments were run on the author's machine, and the results were checked by
the author.

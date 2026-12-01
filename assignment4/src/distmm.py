"""
Assignment 4: sequential, parallel and distributed matrix multiplication.

All three versions call the same C kernel (c/blockkernel.c) through ctypes;
NumPy arrays are only used as memory buffers, never to multiply.

Distributed version (Dask distributed):
  * Partitioning: A, B and C are split into a g x g grid of tiles (rows and
    columns cut as evenly as possible). Tile C[i][j] = sum_k A[i][k] B[k][j].
  * Placement: the client scatters the 2 g^2 input tiles to the workers
    (Dask spreads them round-robin). One task per output tile receives the g
    tiles of row i of A and the g tiles of column j of B; the scheduler runs
    it on a worker and moves the tiles it does not hold from other workers.
  * Result: the g^2 output tiles are gathered to the client and assembled
    into the full n x n matrix C.
"""

import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC_C = ROOT / "c" / "blockkernel.c"
LIB = ROOT / "c" / ("blockkernel.dll" if sys.platform == "win32" else "libblockkernel.so")
BLOCK = 64  # block size of the kernel (the value used in Assignment 2)

_lib = None


def build():
    """Compile the kernel library with the same flags on every platform."""
    cmd = ["gcc", "-O2", "-fopenmp", "-shared", "-o", str(LIB), str(SRC_C)]
    if sys.platform != "win32":
        cmd.insert(4, "-fPIC")
    subprocess.run(cmd, check=True)


def lib():
    """Load the kernel library once per process (client or worker)."""
    global _lib
    if _lib is None:
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            # Find libgomp of the GCC that built the library
            gcc_dir = Path(subprocess.run(["where", "gcc"], capture_output=True, text=True)
                           .stdout.splitlines()[0]).parent
            os.add_dll_directory(str(gcc_dir))
        _lib = ctypes.CDLL(str(LIB))
        dptr, cint = ctypes.POINTER(ctypes.c_double), ctypes.c_int
        _lib.block_matmul_add.argtypes = [dptr, dptr, dptr, cint, cint, cint, cint]
        _lib.sequential_matmul.argtypes = [dptr, dptr, dptr, cint, cint]
        _lib.parallel_matmul.argtypes = [dptr, dptr, dptr, cint, cint, cint]
    return _lib


def warm_up():
    """Load the library in a worker before timing."""
    lib()


def _ptr(m):
    return m.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _check(m):
    assert m.dtype == np.float64 and m.flags["C_CONTIGUOUS"], "need C-contiguous float64"


# ---------------------------------------------------------------------------
# Sequential and parallel (shared memory) versions
# ---------------------------------------------------------------------------

def sequential(a, b, c):
    """C = A B, one thread. C is pre-allocated (allocation is not timed)."""
    _check(a), _check(b), _check(c)
    lib().sequential_matmul(_ptr(a), _ptr(b), _ptr(c), a.shape[0], BLOCK)


def parallel(a, b, c, threads):
    """C = A B with `threads` OpenMP threads (row-blocks of C per thread)."""
    _check(a), _check(b), _check(c)
    lib().parallel_matmul(_ptr(a), _ptr(b), _ptr(c), a.shape[0], BLOCK, threads)


# ---------------------------------------------------------------------------
# Distributed version (Dask)
# ---------------------------------------------------------------------------

def cuts(n, g):
    """Boundaries of g nearly equal parts of range(n)."""
    return [round(i * n / g) for i in range(g + 1)]


def split(m, g):
    """Split a square matrix into a g x g grid of C-contiguous tiles."""
    e = cuts(m.shape[0], g)
    return [[np.ascontiguousarray(m[e[i]:e[i + 1], e[j]:e[j + 1]]) for j in range(g)]
            for i in range(g)]


def tile_task(a_row, b_col):
    """Worker task: one output tile = sum over k of A[i][k] @ B[k][j]."""
    c = np.zeros((a_row[0].shape[0], b_col[0].shape[1]))
    for a, b in zip(a_row, b_col):
        lib().block_matmul_add(_ptr(a), _ptr(b), _ptr(c),
                               a.shape[0], a.shape[1], b.shape[1], BLOCK)
    return c


def distributed(client, a, b, g):
    """C = A B on the Dask cluster. Returns C and the duration of each phase.

    The phases run one after another (the client waits for each one), so they
    add up to the end-to-end time:
      partition  cut A and B into tiles in the client
      scatter    send the input tiles from the client to the workers
      compute    run the g^2 tile tasks, including moving tiles between workers
      collect    gather the output tiles to the client and assemble C
    """
    from distributed import wait

    t = [time.perf_counter()]
    a_t, b_t = split(a, g), split(b, g)
    t.append(time.perf_counter())

    # hash=False gives every scattered tile a fresh key, so repeated runs never
    # reuse (or cancel) the tiles of a previous run
    fa = client.scatter([x for row in a_t for x in row], hash=False)
    fb = client.scatter([x for row in b_t for x in row], hash=False)
    wait(fa + fb)
    t.append(time.perf_counter())

    tasks = [[client.submit(tile_task,
                            [fa[i * g + k] for k in range(g)],
                            [fb[k * g + j] for k in range(g)], pure=False)
              for j in range(g)] for i in range(g)]
    wait([f for row in tasks for f in row])
    t.append(time.perf_counter())

    tiles = client.gather(tasks)
    c = np.block(tiles)
    t.append(time.perf_counter())

    client.cancel(fa + fb + [f for row in tasks for f in row])
    names = ["partition", "scatter", "compute", "collect"]
    phases = {name: t[i + 1] - t[i] for i, name in enumerate(names)}
    phases["end_to_end"] = t[-1] - t[0]
    return c, phases


def worker_peak_memory():
    """Peak memory (bytes) of the current process; run on every worker."""
    import psutil
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):          # Windows: peak working set
        return info.peak_wset
    import resource                          # Linux: maximum resident set
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

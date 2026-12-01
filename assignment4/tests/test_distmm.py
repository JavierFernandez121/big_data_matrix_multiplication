"""
Correctness tests for the sequential, parallel and distributed versions.

Every result is compared with NumPy (used only as the reference) using
|x - y| <= atol + rtol * |y|. The cases include sizes that are not multiples
of the kernel block (64) or of the tile grid, so uneven edge tiles are tested,
grids larger than the number of workers, and a 1 x 1 grid.

Usage (from the repository root):
    python assignment4/tests/test_distmm.py
"""

import os
import sys
from pathlib import Path

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [SRC_DIR, os.environ.get("PYTHONPATH")]))
sys.path.insert(0, SRC_DIR)

import numpy as np  # noqa: E402

import distmm  # noqa: E402

RTOL, ATOL = 1e-9, 1e-12


def check(name, c, ref, results):
    ok = c.shape == ref.shape and np.allclose(c, ref, rtol=RTOL, atol=ATOL)
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")


def main():
    from distributed import Client, LocalCluster

    distmm.build()
    rng = np.random.default_rng(2026)
    a2, b2 = np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[5.0, 6.0], [7.0, 8.0]])
    cases = [("2x2 known", a2, b2)] + [
        (f"n={n}", rng.random((n, n)), rng.random((n, n))) for n in (1, 63, 64, 101, 257)]
    cases.append(("n=101 negative values", rng.uniform(-1, 1, (101, 101)),
                  rng.uniform(-1, 1, (101, 101))))
    results = []

    print("Sequential and parallel (OpenMP)")
    for name, a, b in cases:
        ref, c = a @ b, np.empty_like(a)
        distmm.sequential(a, b, c)
        check(f"sequential {name}", c, ref, results)
        for p in (1, 2, 3, 8):
            c.fill(np.nan)                     # results must not depend on old contents
            distmm.parallel(a, b, c, p)
            check(f"parallel p={p} {name}", c, ref, results)

    print("Distributed (Dask, 3 workers)")
    with LocalCluster(n_workers=3, threads_per_worker=1, processes=True,
                      dashboard_address=None) as cluster, Client(cluster) as client:
        for name, a, b in cases:
            for g in (1, 2, 3, 5):
                if g <= a.shape[0]:
                    c, _ = distmm.distributed(client, a, b, g)
                    check(f"distributed g={g} {name}", c, a @ b, results)
        # The known 2x2 product, exactly
        c, _ = distmm.distributed(client, a2, b2, 2)
        ok = np.array_equal(c, [[19.0, 22.0], [43.0, 50.0]])
        results.append(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  distributed 2x2 exact values")

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

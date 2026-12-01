"""
Benchmark driver for Assignment 4 (sequential vs parallel vs distributed).

Experiments (same inputs as Assignment 2: data/A_<n>.bin, data/B_<n>.bin):
  scaling  for every n: the sequential version, the OpenMP version with
           p = 1, 2, 4, 6, 8 threads and the Dask version with w = 1, 2, 4, 6, 8
           workers (one process and one thread each) on a 4 x 4 tile grid
           (strong scaling: n fixed, more resources).
  grid     n = 2000 with 4 workers and grids g = 2, 4, 8 (granularity).

For every configuration: --warmup runs (excluded) and --reps measured runs.
A fresh Dask cluster is started for every (n, workers, grid); its start-up
time is recorded as setup_s and is not part of the multiplication time.

Budget: a configuration is skipped (skipped_budget) when its time predicted
from the previous size (n^3 growth) exceeds --budget seconds per run.

Columns of the raw CSV (one row per run):
  time_s           sequential/parallel: zeroing C + multiplication;
                   distributed: end-to-end = partition + scatter + compute + collect
  partition_s ...  the four sequential phases of the distributed run
  task_compute_s   sum over tasks of the time spent in the C kernel (all workers)
  task_transfer_s  sum over tasks of the time spent receiving tiles from other
                   workers (overlaps with computation on other workers)
  transfer_mb      bytes moved between workers during the run
  client_peak_mb   peak memory of the client process so far (lifetime peak)
  worker_peak_mb_* peak memory of the worker processes (max and sum)
  max_rel_err      max |C - C_seq| / max |C_seq| against the sequential result

Outputs in assignment4/results/raw/: bench_<timestamp>.csv and env_<timestamp>.txt

Usage (from the repository root):
    python assignment4/benchmarks/run_benchmark.py
    python assignment4/benchmarks/run_benchmark.py --sizes 1000 --workers 1 2 --reps 2
"""

import argparse
import csv
import datetime as dt
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

# One thread per worker process: set before NumPy/Dask start any worker
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
# Worker processes must be able to import distmm
SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [SRC_DIR, os.environ.get("PYTHONPATH")]))

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, SRC_DIR)
import distmm  # noqa: E402

DATA, RAW = ROOT / "data", ROOT / "results" / "raw"
FIELDS = ["experiment", "version", "n", "workers", "grid", "phase", "rep", "time_s",
          "partition_s", "scatter_s", "compute_s", "collect_s", "task_compute_s",
          "task_transfer_s", "transfer_mb", "setup_s", "client_peak_mb",
          "worker_peak_mb_max", "worker_peak_mb_sum", "checksum", "max_rel_err", "status"]


def load(n):
    if not (DATA / f"B_{n}.bin").exists():
        subprocess.run([sys.executable, str(DATA / "generate_matrices.py"), str(n)], check=True)
    return [np.fromfile(DATA / f"{m}_{n}.bin", dtype="<f8").reshape(n, n) for m in "AB"]


def client_peak_mb():
    info = psutil.Process().memory_info()
    return round(getattr(info, "peak_wset", info.rss) / 1e6, 2)


def incoming_bytes(dask_worker, since):
    """Bytes this worker received from other workers since wall time `since`."""
    return sum(e["total"] for e in dask_worker.transfer_incoming_log if e["start"] >= since)


def cpu_name():
    if sys.platform == "win32":
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


class Runner:
    def __init__(self, writer, args):
        self.writer, self.args, self.last = writer, args, {}

    def over_budget(self, key, n):
        if key not in self.last:
            return False
        prev_n, prev_t = self.last[key]
        return prev_t * (n / prev_n) ** 3 > self.args.budget

    def write(self, **row):
        self.writer.writerow(row)

    def runs(self):
        a = self.args
        return [("warmup", r + 1) for r in range(a.warmup)] + \
               [("measure", r + 1) for r in range(a.reps)]

    def shared(self, version, n, p, a, b, c_ref):
        key = (version, p)
        base = dict(experiment="scaling", version=version, n=n, workers=p, grid="")
        if self.over_budget(key, n):
            self.write(**base, status="skipped_budget")
            print(f"  {version:<11} p={p}: skipped (over budget)")
            return None
        c, times = np.empty((n, n)), []
        for phase, rep in self.runs():
            t0 = time.perf_counter()
            distmm.sequential(a, b, c) if version == "sequential" else distmm.parallel(a, b, c, p)
            t = time.perf_counter() - t0
            err = 0.0 if c_ref is None else float(np.abs(c - c_ref).max() / np.abs(c_ref).max())
            self.write(**base, phase=phase, rep=rep, time_s=f"{t:.6f}",
                       client_peak_mb=client_peak_mb(), checksum=f"{c.sum():.10e}",
                       max_rel_err=f"{err:.2e}", status="ok")
            times.append(t) if phase == "measure" else None
        self.last[key] = (n, float(np.median(times)))
        print(f"  {version:<11} p={p}: median {np.median(times):.3f} s")
        return c

    def distributed(self, experiment, n, w, g, a, b, c_ref):
        from distributed import Client, LocalCluster, get_task_stream
        key = (experiment, w, g)
        base = dict(experiment=experiment, version="distributed", n=n, workers=w, grid=g)
        if self.over_budget(key, n):
            self.write(**base, status="skipped_budget")
            print(f"  distributed w={w} g={g}: skipped (over budget)")
            return
        t0 = time.perf_counter()
        with LocalCluster(n_workers=w, threads_per_worker=1, processes=True,
                          dashboard_address=None) as cluster, Client(cluster) as client:
            client.run(distmm.warm_up)  # load the C library in every worker
            setup = time.perf_counter() - t0
            times = []
            for phase, rep in self.runs():
                since = time.time()
                with get_task_stream(client) as ts:
                    c, ph = distmm.distributed(client, a, b, g)
                steps = [s for task in ts.data for s in task["startstops"]]
                busy = {k: sum(s["stop"] - s["start"] for s in steps if s["action"] == k)
                        for k in ("compute", "transfer")}
                moved = sum(client.run(incoming_bytes, since=since).values())
                peaks = [v / 1e6 for v in client.run(distmm.worker_peak_memory).values()]
                err = float(np.abs(c - c_ref).max() / np.abs(c_ref).max())
                self.write(**base, phase=phase, rep=rep, time_s=f"{ph['end_to_end']:.6f}",
                           **{f"{k}_s": f"{ph[k]:.6f}" for k in
                              ("partition", "scatter", "compute", "collect")},
                           task_compute_s=f"{busy['compute']:.6f}",
                           task_transfer_s=f"{busy['transfer']:.6f}",
                           transfer_mb=f"{moved / 1e6:.2f}", setup_s=f"{setup:.3f}",
                           client_peak_mb=client_peak_mb(),
                           worker_peak_mb_max=f"{max(peaks):.2f}",
                           worker_peak_mb_sum=f"{sum(peaks):.2f}",
                           checksum=f"{c.sum():.10e}", max_rel_err=f"{err:.2e}", status="ok")
                times.append(ph["end_to_end"]) if phase == "measure" else None
        self.last[key] = (n, float(np.median(times)))
        print(f"  distributed w={w} g={g}: median {np.median(times):.3f} s "
              f"(setup {setup:.1f} s)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 2000, 3000])
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 6, 8])
    parser.add_argument("--grid", type=int, default=4)
    parser.add_argument("--grid-sweep", type=int, nargs="*", default=[2, 4, 8])
    parser.add_argument("--grid-sweep-n", type=int, default=2000)
    parser.add_argument("--grid-sweep-workers", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--budget", type=float, default=120.0)
    args = parser.parse_args()
    args.sizes.sort()

    import dask
    import distributed
    distmm.build()
    RAW.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path, env_path = RAW / f"bench_{stamp}.csv", RAW / f"env_{stamp}.txt"
    gcc = subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout
    env_path.write_text("\n".join([
        f"date: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"os: {platform.platform()}",
        f"cpu: {cpu_name()}",
        f"cpu_cores_physical: {psutil.cpu_count(logical=False)}",
        f"cpu_cores_logical: {psutil.cpu_count(logical=True)}",
        f"ram_gb: {psutil.virtual_memory().total / 1e9:.1f}",
        f"python: {platform.python_version()}",
        f"numpy: {np.__version__}", f"dask: {dask.__version__}",
        f"distributed: {distributed.__version__}",
        f"gcc: {gcc.splitlines()[0]}",
        "c_flags: -O2 -fopenmp -shared", f"kernel_block_size: {distmm.BLOCK}",
        "cluster: dask LocalCluster on this machine, processes=True, threads_per_worker=1",
        "network: workers talk over TCP on localhost (no physical network)",
        f"sizes: {args.sizes}", f"workers_and_threads: {args.workers}",
        f"grid: {args.grid}", f"grid_sweep: {args.grid_sweep} at n={args.grid_sweep_n}, "
                              f"workers={args.grid_sweep_workers}",
        f"warmup_runs: {args.warmup}", f"measured_runs: {args.reps}",
        f"budget_per_multiplication_s: {args.budget}",
    ]) + "\n", encoding="utf-8")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        runner = Runner(writer, args)
        for n in args.sizes:
            print(f"\nn = {n}")
            a, b = load(n)
            c_ref = runner.shared("sequential", n, 1, a, b, None)
            if c_ref is None:                     # sequential over budget: compare with NumPy
                c_ref = a @ b
            for p in args.workers:
                runner.shared("parallel", n, p, a, b, c_ref)
            for w in args.workers:
                runner.distributed("scaling", n, w, args.grid, a, b, c_ref)
            if n == args.grid_sweep_n:
                for g in args.grid_sweep:
                    runner.distributed("grid", n, args.grid_sweep_workers, g, a, b, c_ref)
            f.flush()
    print(f"\nSaved {csv_path}\n      {env_path}")


if __name__ == "__main__":
    main()

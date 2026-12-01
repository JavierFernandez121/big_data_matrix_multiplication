"""
Analysis for Assignment 4: summary tables and figures from the raw benchmark CSV.

Statistics use the measured runs only (warm-up excluded): median and
IQR% = (Q3 - Q1) / median. Speedup = median sequential time / median time;
efficiency = speedup / resources (threads or workers).

Usage (from the repository root):
    python assignment4/analysis/analyze.py                 # newest raw file
    python assignment4/analysis/analyze.py path/to/bench.csv
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW, FIG = ROOT / "results" / "raw", ROOT / "results" / "figures"
COLS = ["time_s", "partition_s", "scatter_s", "compute_s", "collect_s", "task_compute_s",
        "task_transfer_s", "transfer_mb", "setup_s", "worker_peak_mb_max",
        "worker_peak_mb_sum", "client_peak_mb"]
LABEL = {"sequential": "Sequential", "parallel": "Parallel (OpenMP threads)",
         "distributed": "Distributed (Dask workers)"}


def summarise(df):
    df = df.assign(grid=df.grid.fillna(0).astype(int))  # 0 = no tile grid
    m = df[df.phase == "measure"]
    keys = ["experiment", "version", "n", "workers", "grid"]
    g = m.groupby(keys)
    s = g[COLS].median()
    q = g["time_s"].quantile([0.25, 0.75]).unstack()
    s["iqr_pct"] = 100 * (q[0.75] - q[0.25]) / s["time_s"]
    s["runs"] = g.size()
    s["max_rel_err"] = g["max_rel_err"].max()
    s = s.reset_index()
    seq = s[s.version == "sequential"].set_index("n")["time_s"]
    s["speedup"] = s["n"].map(seq) / s["time_s"]
    s["efficiency"] = s["speedup"] / s["workers"]
    skipped = df[df.status != "ok"][keys + ["status"]]
    return s, skipped


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(RAW.glob("bench_*.csv"))[-1]
    df = pd.read_csv(path)
    FIG.mkdir(parents=True, exist_ok=True)
    s, skipped = summarise(df)
    scaling = s[s.experiment == "scaling"]
    out = ["version", "n", "workers", "grid", "time_s", "iqr_pct", "runs", "speedup",
           "efficiency", "scatter_s", "compute_s", "collect_s", "task_compute_s",
           "task_transfer_s", "transfer_mb", "setup_s", "worker_peak_mb_max",
           "worker_peak_mb_sum", "client_peak_mb", "max_rel_err"]
    scaling[out].round(4).to_csv(ROOT / "results" / "summary_scaling.csv", index=False)
    s[s.experiment == "grid"][out].round(4).to_csv(ROOT / "results" / "summary_grid.csv",
                                                     index=False)
    sizes = sorted(scaling.n.unique())

    # 1. Execution time vs resources, one panel per n
    fig, axes = plt.subplots(1, len(sizes), figsize=(4 * len(sizes), 3.4), squeeze=False)
    axes = axes[0]
    for ax, n in zip(axes, sizes):
        d = scaling[scaling.n == n]
        for v, mk in (("parallel", "o-"), ("distributed", "s-")):
            dv = d[d.version == v]
            ax.plot(dv.workers, dv.time_s, mk, label=LABEL[v])
        ax.axhline(d[d.version == "sequential"].time_s.iloc[0], color="gray", ls="--",
                   label=LABEL["sequential"])
        ax.set(title=f"n = {n}", xlabel="threads / workers", ylabel="median time (s)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    save(fig, "time_vs_resources.png")

    # 2. Speedup and efficiency
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    for n, color in zip(sizes, ("C0", "C1", "C2", "C3")):   # colour = n, line = version
        for v, ls, mk in (("parallel", "-", "o"), ("distributed", "--", "s")):
            d = scaling[(scaling.n == n) & (scaling.version == v)]
            a1.plot(d.workers, d.speedup, ls, marker=mk, color=color, label=f"{v}, n={n}")
            a2.plot(d.workers, d.efficiency, ls, marker=mk, color=color)
    top = scaling.workers.max()
    a1.plot([1, top], [1, top], ":", color="gray", label="ideal")
    a1.set(xlabel="threads / workers", ylabel="speedup vs sequential")
    a2.axhline(1, ls=":", color="gray")
    a2.set(xlabel="threads / workers", ylabel="efficiency")
    for a in (a1, a2):
        a.grid(alpha=0.3)
    a1.legend(fontsize=6)
    save(fig, "speedup_efficiency.png")

    # 3. Distributed time broken into phases (largest n)
    n = sizes[-1]
    d = scaling[(scaling.n == n) & (scaling.version == "distributed")]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    bottom = 0
    for col, lab in (("partition_s", "partition"), ("scatter_s", "scatter (client to workers)"),
                     ("compute_s", "compute (tasks + tile transfers)"),
                     ("collect_s", "collect (gather + assemble)")):
        ax.bar(d.workers.astype(str), d[col], bottom=bottom, label=lab)
        bottom = bottom + d[col].values
    ax.set(title=f"Distributed phases, n = {n}", xlabel="workers", ylabel="median time (s)")
    ax.legend(fontsize=7)
    save(fig, "distributed_phases.png")

    # 4. Data movement and memory vs workers
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    for n in sizes:
        d = scaling[(scaling.n == n) & (scaling.version == "distributed")]
        a1.plot(d.workers, d.transfer_mb, "o-", label=f"n={n}")
        a2.plot(d.workers, d.worker_peak_mb_sum, "o-", label=f"n={n}")
    a1.set(xlabel="workers", ylabel="MB moved between workers per run")
    a2.set(xlabel="workers", ylabel="sum of worker peak memory (MB)")
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    save(fig, "transfer_memory.png")

    # 5. Grid granularity
    g = s[s.experiment == "grid"]
    if len(g):
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.bar([f"{int(x)}x{int(x)}" for x in g.grid], g.compute_s, label="compute")
        ax.bar([f"{int(x)}x{int(x)}" for x in g.grid], g.time_s - g.compute_s,
               bottom=g.compute_s, label="partition + scatter + collect")
        ax.set(title=f"Tile grid, n = {int(g.n.iloc[0])}, {int(g.workers.iloc[0])} workers",
               xlabel="grid", ylabel="median time (s)")
        ax.legend(fontsize=7)
        save(fig, "grid.png")

    pd.set_option("display.width", 200)
    print(scaling[["version", "n", "workers", "time_s", "iqr_pct", "speedup", "efficiency",
                   "transfer_mb", "setup_s"]].round(3).to_string(index=False))
    print(g[["grid", "time_s", "compute_s", "transfer_mb"]].round(3).to_string(index=False))
    print("max relative error vs sequential:", s.max_rel_err.max())
    print("non-ok configurations:\n", skipped.to_string(index=False) if len(skipped) else "none")


if __name__ == "__main__":
    main()

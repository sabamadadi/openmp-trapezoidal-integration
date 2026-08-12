#!/usr/bin/env python3
"""Create all plots and derived speedup/efficiency tables from experiment CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

NUMERIC_COLUMNS = [
    "chunk", "n", "requested_threads", "actual_threads", "repeats", "warmup",
    "a", "b", "approximation", "exact", "abs_error", "min_time_sec",
    "mean_time_sec", "stddev_time_sec", "max_time_sec", "trial",
]


def load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    for column in NUMERIC_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def save_current(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Created {path}")


def plot_accuracy(results_dir: Path, figures_dir: Path) -> None:
    path = results_dir / "accuracy.csv"
    if not path.exists():
        return
    df = load_csv(path)

    # Show the serial curve and one parallel curve for each tested thread count.
    plt.figure(figsize=(9, 6))
    serial = df[df["method"] == "serial"].sort_values("n")
    if not serial.empty:
        plt.loglog(serial["n"], serial["abs_error"], marker="o", label="Serial")

    parallel = df[df["method"] == "reduction"]
    for p, group in parallel.groupby("actual_threads"):
        group = group.sort_values("n")
        plt.loglog(group["n"], group["abs_error"], marker="o", label=f"Reduction, P={int(p)}")

    plt.xlabel("Number of trapezoids (n)")
    plt.ylabel("Absolute error")
    plt.title("Numerical accuracy of the trapezoidal rule")
    plt.grid(True, which="both")
    plt.legend()
    save_current(figures_dir / "accuracy.png")

    # Difference between parallel and serial approximations.
    serial_values = serial[["n", "approximation"]].rename(columns={"approximation": "serial_approx"})
    comparison = parallel.merge(serial_values, on="n", how="inner")
    comparison["parallel_serial_difference"] = (
        comparison["approximation"] - comparison["serial_approx"]
    ).abs()

    plt.figure(figsize=(9, 6))
    for p, group in comparison.groupby("actual_threads"):
        group = group.sort_values("n")
        positive = group["parallel_serial_difference"].clip(lower=1e-20)
        plt.loglog(group["n"], positive, marker="o", label=f"P={int(p)}")
    plt.xlabel("Number of trapezoids (n)")
    plt.ylabel("|I_parallel - I_serial|")
    plt.title("Agreement between serial and OpenMP results")
    plt.grid(True, which="both")
    plt.legend()
    save_current(figures_dir / "serial_parallel_difference.png")


def performance_metrics(df: pd.DataFrame) -> pd.DataFrame:
    parallel = df[df["method"] == "reduction"].copy()
    baselines = (
        parallel[parallel["actual_threads"] == 1][["n", "min_time_sec"]]
        .rename(columns={"min_time_sec": "t1_sec"})
    )
    metrics = parallel.merge(baselines, on="n", how="left")
    metrics["speedup"] = metrics["t1_sec"] / metrics["min_time_sec"]
    metrics["efficiency"] = metrics["speedup"] / metrics["actual_threads"]
    return metrics.sort_values(["n", "actual_threads"])


def plot_performance(results_dir: Path, figures_dir: Path) -> None:
    path = results_dir / "performance.csv"
    if not path.exists():
        return
    df = load_csv(path)
    metrics = performance_metrics(df)
    metrics.to_csv(results_dir / "performance_with_metrics.csv", index=False)

    plt.figure(figsize=(9, 6))
    for n, group in metrics.groupby("n"):
        group = group.sort_values("actual_threads")
        plt.plot(group["actual_threads"], group["min_time_sec"], marker="o", label=f"n={int(n):,}")
    plt.xlabel("OpenMP threads")
    plt.ylabel("Minimum elapsed time (seconds)")
    plt.title("Runtime versus thread count")
    plt.xticks(sorted(metrics["actual_threads"].unique()))
    plt.grid(True)
    plt.legend()
    save_current(figures_dir / "runtime.png")

    plt.figure(figsize=(9, 6))
    for n, group in metrics.groupby("n"):
        group = group.sort_values("actual_threads")
        plt.plot(group["actual_threads"], group["speedup"], marker="o", label=f"n={int(n):,}")
    max_p = int(metrics["actual_threads"].max())
    plt.plot([1, max_p], [1, max_p], linestyle="--", label="Ideal speedup")
    plt.xlabel("OpenMP threads")
    plt.ylabel("Speedup = T1 / Tp")
    plt.title("Speedup")
    plt.xticks(sorted(metrics["actual_threads"].unique()))
    plt.grid(True)
    plt.legend()
    save_current(figures_dir / "speedup.png")

    plt.figure(figsize=(9, 6))
    for n, group in metrics.groupby("n"):
        group = group.sort_values("actual_threads")
        plt.plot(group["actual_threads"], group["efficiency"], marker="o", label=f"n={int(n):,}")
    plt.axhline(1.0, linestyle="--", label="Ideal efficiency")
    plt.xlabel("OpenMP threads")
    plt.ylabel("Efficiency = speedup / P")
    plt.title("Parallel efficiency")
    plt.xticks(sorted(metrics["actual_threads"].unique()))
    plt.grid(True)
    plt.legend()
    save_current(figures_dir / "efficiency.png")

    # Serial baseline compared with one-thread OpenMP overhead.
    serial = df[df["method"] == "serial"][["n", "min_time_sec"]].rename(
        columns={"min_time_sec": "serial_time_sec"}
    )
    one_thread = metrics[metrics["actual_threads"] == 1][["n", "min_time_sec"]].rename(
        columns={"min_time_sec": "openmp_1_thread_sec"}
    )
    overhead = serial.merge(one_thread, on="n")
    overhead["openmp_overhead_ratio"] = overhead["openmp_1_thread_sec"] / overhead["serial_time_sec"]
    overhead.to_csv(results_dir / "serial_openmp_overhead.csv", index=False)


def plot_synchronization(results_dir: Path, figures_dir: Path) -> None:
    path = results_dir / "synchronization.csv"
    if not path.exists():
        return
    df = load_csv(path)
    plt.figure(figsize=(9, 6))
    for method, group in df.groupby("method"):
        group = group.sort_values("actual_threads")
        plt.plot(group["actual_threads"], group["min_time_sec"], marker="o", label=method)
    plt.xlabel("OpenMP threads")
    plt.ylabel("Minimum elapsed time (seconds)")
    plt.title("Synchronization strategy comparison")
    plt.xticks(sorted(df["actual_threads"].unique()))
    plt.yscale("log")
    plt.grid(True, which="both")
    plt.legend()
    save_current(figures_dir / "synchronization_methods.png")


def plot_schedules(results_dir: Path, figures_dir: Path) -> None:
    path = results_dir / "schedules.csv"
    if not path.exists():
        return
    df = load_csv(path)
    plt.figure(figsize=(9, 6))
    for schedule, group in df.groupby("schedule"):
        group = group.sort_values("actual_threads")
        label = schedule
        if schedule in {"dynamic", "guided"}:
            chunk = int(group["chunk"].iloc[0])
            label = f"{schedule}, chunk={chunk}"
        plt.plot(group["actual_threads"], group["min_time_sec"], marker="o", label=label)
    plt.xlabel("OpenMP threads")
    plt.ylabel("Minimum elapsed time (seconds)")
    plt.title("OpenMP schedule comparison")
    plt.xticks(sorted(df["actual_threads"].unique()))
    plt.grid(True)
    plt.legend()
    save_current(figures_dir / "schedules.png")


def plot_race(results_dir: Path, figures_dir: Path) -> None:
    path = results_dir / "race.csv"
    if not path.exists():
        return
    df = load_csv(path)
    plt.figure(figsize=(9, 6))
    for method, group in df.groupby("method"):
        group = group.sort_values("trial")
        errors = group["abs_error"].clip(lower=1e-20)
        plt.semilogy(group["trial"], errors, marker="o", label=method)
    plt.xlabel("Independent trial")
    plt.ylabel("Absolute error")
    plt.title("Effect of the race condition on correctness")
    plt.grid(True, which="both")
    plt.legend()
    save_current(figures_dir / "race_condition_error.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    plot_accuracy(args.results_dir, args.figures_dir)
    plot_performance(args.results_dir, args.figures_dir)
    plot_synchronization(args.results_dir, args.figures_dir)
    plot_schedules(args.results_dir, args.figures_dir)
    plot_race(args.results_dir, args.figures_dir)
    print("Plot generation completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

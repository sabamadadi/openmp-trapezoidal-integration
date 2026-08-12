#!/usr/bin/env python3
"""Run all numerical-accuracy, OpenMP-performance, scheduling, and race experiments."""

from __future__ import annotations

import argparse
import csv
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Iterable

CSV_FIELDS = [
    "method", "schedule", "chunk", "n", "requested_threads", "actual_threads",
    "repeats", "warmup", "a", "b", "approximation", "exact", "abs_error",
    "min_time_sec", "mean_time_sec", "stddev_time_sec", "max_time_sec",
]

PROFILES = {
    "quick": {
        "accuracy_ns": [1_000, 10_000, 100_000, 1_000_000],
        "performance_ns": [100_000, 1_000_000, 5_000_000],
        "sync_n": 50_000,
        "schedule_n": 2_000_000,
        "race_n": 100_000,
        "repeats": 2,
        "warmup": 0,
        "race_trials": 5,
    },
    "standard": {
        "accuracy_ns": [1_000, 10_000, 100_000, 1_000_000],
        "performance_ns": [1_000_000, 10_000_000, 50_000_000],
        "sync_n": 300_000,
        "schedule_n": 20_000_000,
        "race_n": 1_000_000,
        "repeats": 5,
        "warmup": 1,
        "race_trials": 10,
    },
    "full": {
        "accuracy_ns": [1_000, 10_000, 100_000, 1_000_000, 10_000_000],
        "performance_ns": [1_000_000, 10_000_000, 50_000_000, 100_000_000],
        "sync_n": 1_000_000,
        "schedule_n": 100_000_000,
        "race_n": 5_000_000,
        "repeats": 7,
        "warmup": 1,
        "race_trials": 20,
    },
}


def parse_int_list(text: str) -> list[int]:
    values = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if value < 1:
            raise argparse.ArgumentTypeError("list values must be positive integers")
        values.append(value)
    if not values:
        raise argparse.ArgumentTypeError("the list cannot be empty")
    return values


def run_command(command: list[str], env: dict[str, str] | None = None) -> dict[str, str]:
    print("+", shlex.join(command), flush=True)
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        capture_output=True,
        env=env,
    )
    if completed.stderr.strip():
        print(completed.stderr, file=sys.stderr)

    rows = list(csv.DictReader(completed.stdout.splitlines()))
    if len(rows) != 1:
        raise RuntimeError(
            f"Expected exactly one CSV data row, received {len(rows)}.\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return rows[0]


def execute_case(
    exe: Path,
    *,
    mode: str,
    n: int,
    threads: int,
    repeats: int,
    warmup: int,
    schedule: str = "static",
    chunk: int = 0,
    a: float = 0.0,
    b: float = 3.141592653589793,
) -> dict[str, str]:
    command = [
        str(exe),
        "--mode", mode,
        "--n", str(n),
        "--threads", str(threads),
        "--schedule", schedule,
        "--chunk", str(chunk),
        "--repeats", str(repeats),
        "--warmup", str(warmup),
        "--a", repr(a),
        "--b", repr(b),
        "--csv",
        "--header",
    ]

    env = os.environ.copy()
    env["OMP_DYNAMIC"] = "FALSE"
    # Thread binding is intentionally not forced here because valid OMP_PLACES
    # values depend on the operating system/container topology. Advanced users
    # may set OMP_PROC_BIND and OMP_PLACES in their shell before running.
    return run_command(command, env=env)


def write_rows(path: Path, rows: Iterable[dict[str, object]], extra_fields: list[str] | None = None) -> None:
    rows = list(rows)
    extras = extra_fields or []
    fieldnames = extras + CSV_FIELDS
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"Wrote {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=Path("./trapezoid_openmp"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--profile", choices=PROFILES, default="standard")
    parser.add_argument("--threads", type=parse_int_list, default=parse_int_list("1,2,4,8"))
    parser.add_argument("--accuracy-ns", type=parse_int_list)
    parser.add_argument("--performance-ns", type=parse_int_list)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--skip-synchronization", action="store_true")
    parser.add_argument("--skip-schedules", action="store_true")
    parser.add_argument("--skip-race", action="store_true")
    args = parser.parse_args()

    exe = args.exe.resolve()
    if not exe.exists():
        parser.error(f"executable not found: {exe}; run `make` first")

    profile = PROFILES[args.profile]
    accuracy_ns = args.accuracy_ns or profile["accuracy_ns"]
    performance_ns = args.performance_ns or profile["performance_ns"]
    repeats = args.repeats if args.repeats is not None else profile["repeats"]
    warmup = args.warmup if args.warmup is not None else profile["warmup"]
    threads = sorted(set(args.threads))
    max_threads = max(threads)

    if repeats < 1 or warmup < 0:
        parser.error("--repeats must be >= 1 and --warmup must be >= 0")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    system_info = args.out_dir / "system_info.txt"
    system_info.write_text(
        "\n".join([
            f"platform={platform.platform()}",
            f"python={platform.python_version()}",
            f"logical_cpus={os.cpu_count()}",
            f"profile={args.profile}",
            f"threads={','.join(map(str, threads))}",
            f"repeats={repeats}",
            f"warmup={warmup}",
            f"OMP_PROC_BIND={os.environ.get('OMP_PROC_BIND', 'not set')}",
            f"OMP_PLACES={os.environ.get('OMP_PLACES', 'not set')}",
        ]) + "\n",
        encoding="utf-8",
    )

    # 1) Numerical accuracy: serial and recommended reduction implementation.
    accuracy_rows: list[dict[str, object]] = []
    for n in accuracy_ns:
        accuracy_rows.append(execute_case(
            exe, mode="serial", n=n, threads=1, repeats=repeats, warmup=warmup
        ))
        for p in threads:
            accuracy_rows.append(execute_case(
                exe, mode="reduction", n=n, threads=p,
                repeats=repeats, warmup=warmup, schedule="static"
            ))
    write_rows(args.out_dir / "accuracy.csv", accuracy_rows)

    # 2) Parallel performance for several problem sizes.
    performance_rows: list[dict[str, object]] = []
    for n in performance_ns:
        # Separate pure serial reference.
        performance_rows.append(execute_case(
            exe, mode="serial", n=n, threads=1, repeats=repeats, warmup=warmup
        ))
        # Speedup/efficiency use the reduction implementation at p=1 as T1.
        for p in threads:
            performance_rows.append(execute_case(
                exe, mode="reduction", n=n, threads=p,
                repeats=repeats, warmup=warmup, schedule="static"
            ))
    write_rows(args.out_dir / "performance.csv", performance_rows)

    # 3) Synchronization-method comparison.
    if not args.skip_synchronization:
        sync_rows: list[dict[str, object]] = []
        sync_n = int(profile["sync_n"])
        for method in ("reduction", "local", "critical"):
            for p in threads:
                # Critical-per-iteration is deliberately expensive; fewer repetitions are enough.
                method_repeats = max(1, min(repeats, 3)) if method == "critical" else repeats
                method_warmup = 0 if method == "critical" else warmup
                sync_rows.append(execute_case(
                    exe, mode=method, n=sync_n, threads=p,
                    repeats=method_repeats, warmup=method_warmup, schedule="static"
                ))
        write_rows(args.out_dir / "synchronization.csv", sync_rows)

    # 4) OpenMP schedule comparison (bonus section in the assignment).
    if not args.skip_schedules:
        schedule_rows: list[dict[str, object]] = []
        schedule_n = int(profile["schedule_n"])
        for schedule, chunk in (("static", 0), ("static1", 1), ("dynamic", 64), ("guided", 64)):
            for p in threads:
                schedule_rows.append(execute_case(
                    exe, mode="reduction", n=schedule_n, threads=p,
                    repeats=repeats, warmup=warmup,
                    schedule=schedule, chunk=chunk,
                ))
        write_rows(args.out_dir / "schedules.csv", schedule_rows)

    # 5) Repeated independent runs to expose race-condition nondeterminism.
    if not args.skip_race:
        race_rows: list[dict[str, object]] = []
        race_n = int(profile["race_n"])
        race_trials = int(profile["race_trials"])
        for trial in range(1, race_trials + 1):
            for method in ("race", "reduction", "local", "critical"):
                row = execute_case(
                    exe, mode=method, n=race_n, threads=max_threads,
                    repeats=1, warmup=0, schedule="static"
                )
                race_rows.append({"trial": trial, **row})
        write_rows(args.out_dir / "race.csv", race_rows, extra_fields=["trial"])

    print("\nAll requested experiments completed.")
    print(f"Results directory: {args.out_dir.resolve()}")
    print("Next command: python3 plot_results.py --results-dir results --figures-dir figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

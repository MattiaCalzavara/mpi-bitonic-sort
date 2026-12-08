"""Measure strong scaling with repeated MPI runs and write CSV to stdout."""
import argparse
import csv
from pathlib import Path
from statistics import mean
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--exponent", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--launcher", default="mpiexec")
    args = parser.parse_args()
    if any(n <= 0 or n & (n - 1) for n in args.ranks) or args.repeats < 1:
        parser.error("Use positive powers of two for --ranks and a positive --repeats.")
    worker = Path(__file__).resolve().parents[1] / "bitonic_sort.py"
    rows = []
    baseline = None
    for ranks in sorted(set([1, *args.ranks])):
        samples = []
        for seed in range(args.repeats):
            command = [
                args.launcher, "-n", str(ranks), sys.executable, str(worker),
                "--exponent", str(args.exponent), "--seed", str(seed),
            ]
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            if result.returncode:
                raise SystemExit(result.stderr or result.stdout)
            sample = next(line for line in result.stdout.splitlines() if line.startswith("CSV_DATA,"))
            _, n, total, compute, communication = sample.split(",")
            samples.append((float(total), float(compute), float(communication)))
        total, compute, communication = map(mean, zip(*samples))
        if ranks == 1:
            baseline = total
        speedup = baseline / total
        rows.append((n, ranks, total, compute, communication, speedup, speedup / ranks))
    writer = csv.writer(sys.stdout)
    writer.writerow(("N", "Ranks", "Mean_Total_Time_sec", "Mean_Compute_Time_sec",
                     "Mean_Comm_Time_sec", "Speedup", "Efficiency"))
    writer.writerows(rows)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Time cpu, gpu1 and gpu2 and write the results table for the README.

Run from the repository root, on the machine with the GPU, after `make`:
    python3 scripts/benchmark.py

Writes results/benchmark.md (hardware, table, checks) and results/logs/*.log.
Missing input files are generated with scripts/generate_data.py.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path
from statistics import median

METHODS = ["cpu", "gpu1", "gpu2"]
# Timer names printed by the program: (algorithm only, including copies).
TIMERS = {
    "cpu": ("Kmeans CPU", "Kmeans CPU"),
    "gpu1": ("Kmeans Algorithm", "Kmeans GPU 1"),
    "gpu2": ("Kmeans Algorithm", "Kmeans GPU 2"),
}


def output_of(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "not available"


def timer(log, name):
    m = re.search(rf"^{re.escape(name)} ran for: ([\d.]+) ms", log, re.M)
    if not m:
        sys.exit(f"timer '{name}' not found in the program output")
    return float(m.group(1))


def fmt(ms):
    return f"{ms:,.1f}".replace(",", " ")


def different_labels(a, b, k):
    """Number of points with different labels (the first k lines are centroids)."""
    diff = 0
    with open(a) as fa, open(b) as fb:
        for i, (x, y) in enumerate(zip(fa, fb)):
            if i >= k and x != y:
                diff += 1
    return diff


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+",
                   default=[100_000, 1_000_000, 10_000_000])
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--binary", default="./KMeans")
    p.add_argument("-d", type=int, default=3)
    p.add_argument("-k", type=int, default=16)
    a = p.parse_args()

    logs = Path("results/logs")
    logs.mkdir(parents=True, exist_ok=True)
    Path("data").mkdir(exist_ok=True)

    rows, checks = [], []
    for n in a.sizes:
        data = Path(f"data/n{n}_d{a.d}_k{a.k}.bin")
        if not data.exists():
            subprocess.run([sys.executable, "scripts/generate_data.py", str(n),
                            str(data), "-d", str(a.d), "-k", str(a.k)], check=True)
        algo, total, iters = {}, {}, {}
        for m in METHODS:
            times = []
            for run in range(1, a.runs + 1):
                print(f"N={n} {m} run {run}/{a.runs}", flush=True)
                r = subprocess.run([a.binary, "bin", m, str(data), f"data/out_{m}.txt"],
                                   capture_output=True, text=True)
                (logs / f"n{n}_{m}_{run}.log").write_text(r.stdout + r.stderr)
                if r.returncode:
                    sys.exit(f"{m} failed:\n{r.stderr}")
                times.append([timer(r.stdout, name) for name in TIMERS[m]])
                iters[m] = len(re.findall(r"^iteration:", r.stdout, re.M))
            algo[m] = median(t[0] for t in times)
            total[m] = median(t[1] for t in times)

        rows.append(
            f"| {n:,} ".replace(",", " ")
            + f"| {iters['cpu']} | {fmt(total['cpu'])} "
            + "".join(f"| {fmt(algo[g])} | {fmt(total[g])} " for g in ("gpu1", "gpu2"))
            + "".join(f"| {total['cpu'] / total[g]:.1f}× " for g in ("gpu1", "gpu2"))
            + "|")
        for g in ("gpu1", "gpu2"):
            diff = different_labels("data/out_cpu.txt", f"data/out_{g}.txt", a.k)
            checks.append(f"- N = {n}, {g}: {iters[g]} iterations (cpu: {iters['cpu']}), "
                          f"{diff} labels different from cpu")

    gpu = output_of(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                     "--format=csv,noheader"])
    nvcc = output_of(["nvcc", "--version"]).splitlines()[-1]
    cpu = re.search(r"Model name:\s*(.+)", output_of(["lscpu"]))
    report = "\n".join([
        f"**GPU:** {gpu}  ",
        f"**CPU:** {cpu.group(1) if cpu else 'not available'}  ",
        f"**Compiler:** {nvcc}",
        "",
        f"d = {a.d}, k = {a.k}, median of {a.runs} runs, times in ms.",
        "",
        "| N | iterations | cpu | gpu1 algorithm | gpu1 with copies "
        "| gpu2 algorithm | gpu2 with copies | speedup gpu1 | speedup gpu2 |",
        "|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
        *rows, "", "Agreement with cpu:", "", *checks, ""])
    Path("results/benchmark.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()

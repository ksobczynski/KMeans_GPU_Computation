#!/usr/bin/env python3
"""Generate a clustered test set in the binary format read by KMeans.

File layout: int32 N, d, k, then N rows of d float64 coordinates.
Uses only the Python standard library.

Example: python3 scripts/generate_data.py 1000000 data/n1000000.bin
"""
import argparse
import random
import sys
from array import array
from pathlib import Path

CHUNK = 100_000  # points generated at a time, keeps memory use low


def write(f, typecode, values):
    a = array(typecode, values)
    if sys.byteorder == "big":
        a.byteswap()  # the file is little-endian
    a.tofile(f)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("n", type=int, help="number of points")
    p.add_argument("output", type=Path)
    p.add_argument("-d", type=int, default=3, help="dimensions (default 3)")
    p.add_argument("-k", type=int, default=16, help="clusters (default 16)")
    p.add_argument("--std", type=float, default=5.0,
                   help="spread of each cluster (default 5); centers lie in [0, 100]")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    # Same limits as src/common/dataset.h
    if not (1 <= a.d <= 20 and 2 <= a.k <= 20 and a.k <= a.n <= 50_000_000):
        p.error("need 1 <= d <= 20, 2 <= k <= 20, k <= n <= 50000000")

    rng = random.Random(a.seed)
    gauss, pick, std = rng.gauss, rng.random, a.std
    centers = [[rng.uniform(0, 100) for _ in range(a.d)] for _ in range(a.k)]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with open(str(a.output), "wb") as f:
        write(f, "i", [a.n, a.d, a.k])
        for start in range(0, a.n, CHUNK):
            points = []
            for _ in range(min(CHUNK, a.n - start)):
                for x in centers[int(pick() * a.k)]:
                    points.append(gauss(x, std))
            write(f, "d", points)
    print(f"{a.output}: N={a.n} d={a.d} k={a.k}")


if __name__ == "__main__":
    main()

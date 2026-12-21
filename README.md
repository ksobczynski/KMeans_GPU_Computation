# KMeans_GPU_Computation
 
K-means clustering in C++ and CUDA, implemented three ways and compared on the same data:
 
| Method | Implementation |
|--------|----------------|
| `cpu`  | Sequential C++, the baseline for speed and correctness |
| `gpu1` | Hand-written CUDA kernels, centroid sums accumulated in shared memory |
| `gpu2` | Thrust: `transform`, `sort_by_key`, `reduce_by_key` |
 
**Best result so far:** 10 million points, 100 iterations in **1.4 s** with `gpu1`, including copies: **44× faster** than the sequential CPU version (63 s).
 
Handles up to 50 million points, 1–20 dimensions and 2–20 clusters, in double precision.
 
## Results
 
d = 3, k = 16, median of 3 runs, times in ms.
 
| N | iterations | cpu | gpu1 algorithm | gpu1 with copies | gpu2 algorithm | gpu2 with copies | speedup gpu1 | speedup gpu2 |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 100 000 | 100 | 723.5 | 25.5 | 28.1 | 107.5 | 120.5 | 25.7× | 6.0× |
| 1 000 000 | 100 | 6 516.9 | 140.4 | 151.8 | 295.1 | 309.4 | 42.9× | 21.1× |
| 10 000 000 | 100 | 63 078.5 | 1 294.7 | 1 418.5 | 2 353.7 | 2 476.7 | 44.5× | 25.5× |
 
**GPU:** NVIDIA Tesla T4 (Turing), driver 580.178.04  
**CPU:** Intel Xeon E5649 @ 2.53 GHz, one thread  
**Compiler:** nvcc, CUDA 12.6, `-O3`
 
*Algorithm* is the iteration loop alone. *With copies* adds GPU memory allocation and transfers in both directions. Speedup is cpu time divided by GPU time with copies. File reading, choice of initial centroids and CUDA context creation are not included.
 
Every run reached the 100-iteration limit, so all methods did the same number of iterations, and both GPU versions gave every point the same label as the CPU version. The baseline is a single thread on a 2011 server CPU; a newer or multithreaded CPU would reduce the speedup.
 
### Why gpu1 and gpu2 differ
 
Both assign points to centroids with the same amount of arithmetic. They differ in how they compute the new centroids.
 
`gpu1` does it in the same pass over the data. Each block of 256 threads adds its points into its own copy of the sums in shared memory, then adds that copy to the global sums once. Threads compete for an address only within their block, and each block sends only k·d + k sums and counts to global memory, however many points it processed.
 
`gpu2` groups the points first. In every iteration it sorts all N labels together with the point indices, then runs one `reduce_by_key` per dimension and one more for the counts. That means several extra passes over N elements, and after sorting the coordinates are read through an index, so neighbouring threads no longer read neighbouring memory. In exchange, the code contains no hand-written kernels or atomics.
 
The measurements agree: `gpu1` is faster at every size, but its lead in the iteration loop shrinks from 4.2× at 100 thousand points to 1.8× at 10 million. This points to a fixed cost per iteration in `gpu2`, which launches many separate Thrust operations however small the data is. With more points that cost matters less, and what remains is the extra work per point: sorting and indexed reads.
 
## Build
 
Requires the NVIDIA CUDA Toolkit (`nvcc`, includes Thrust) and a C++17 host compiler.
 
```bash
make
```
 
This builds two programs that differ only in how they choose the initial centroids:
 
- `KMeans`: the first k points of the input
- `KMeanspp`: k-means++ (runs on the CPU, fixed seed 42)
 
The Makefile targets Turing cards (`-arch=sm_75`). For another architecture, change that flag.
 
## Run
 
```bash
./KMeans <txt|bin> <cpu|gpu1|gpu2> <input_file> <output_file>
```
 
A small example:
 
```bash
printf '4 2 2\n0.0 0.0\n10.0 10.0\n0.0 1.0\n10.0 11.0\n' > example.txt
./KMeans txt gpu1 example.txt example.out
```
 
`example.out` then contains the two centroids, followed by the cluster of each point:
 
```
0.000000 0.500000
10.000000 10.500000
0
1
0
1
```
 
The program also prints the number of points that changed cluster in each iteration, the time of each stage, and the inertia in total and per cluster.
 
### Input formats
 
- **txt**: the first line is `N d k`, then one point per line with d numbers separated by spaces.
- **bin**: three 32-bit integers `N d k`, then N·d 64-bit doubles, point by point.
 
## Reproduce the measurements
 
Requires Python 3.6 or newer, with no extra packages.
 
```bash
make
python3 scripts/benchmark.py
```
 
The script generates the missing data sets, runs each method 3 times per size, checks the GPU labels against the CPU labels, and writes the table to `results/benchmark.md`.
 
## How it works
 
Each iteration assigns every point to its nearest centroid, then moves each centroid to the mean of its points. An empty cluster keeps its centroid. The program stops when no point changes cluster, or after 100 iterations.
 
- **Points are stored by coordinate (SoA).** Coordinate j of point i is at `data[j*N + i]`, so threads handling neighbouring points read neighbouring memory and their reads are coalesced.
- **Centroids are in constant memory.** All threads of a warp read the same centroid coordinate at the same time, which constant memory serves with a single broadcast.
- **The number of dimensions is a template parameter.** The code is compiled separately for each d from 1 to 20, so the compiler knows the length of the inner loops.
 
## Repository layout
 
```
src/
  main.cu           # arguments, timing, choice of method
  kmeans/
    cpu.cpp         # sequential version
    gpu1.cu         # CUDA kernels
    gpu2.cu         # Thrust version
    init.cpp        # initial centroids: first k points, k-means++
  io/               # reading txt/bin input, writing results
  common/           # dataset, GPU buffer, timer, error checks
scripts/
  generate_data.py  # clustered test data in the bin format
  benchmark.py      # measurements and results table
```
 
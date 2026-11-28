#include "cpu.h"
#include <cmath>
#include <cstdio>
#include <vector>
namespace Cpu {
constexpr int ITERS = 100;
Result kmeansCpu(const Dataset &ds) {
  Result r = Result(ds.k * ds.d, ds.N);
  r.fill_centers(ds);
  std::vector<double> sums = std::vector<double>(ds.k * ds.d, 0.0);
  std::vector<int> count = std::vector<int>(ds.k, 0);
  for (int i = 0; i < ITERS; i++) {
    auto changes = iteration(r.centers, r.labels, ds, sums, count);
    if (changes == 0)
      break;
    change_centroids(ds, sums, count, r.centers);
    print_changes(changes, i);
  }
  return r;
}

int iteration(std::vector<double> &centroids, std::vector<int> &labels,
              const Dataset &ds, std::vector<double> &sums,
              std::vector<int> &count) {
  int changes = 0;
  std::fill(sums.begin(), sums.end(), 0.0);
  std::fill(count.begin(), count.end(), 0);
  for (int p = 0; p < ds.N; p++) {
    int best = 0;
    double bestDist = INFINITY;
    for (int c = 0; c < ds.k; c++) {
      double dist = 0.0;
      double diff;
      for (int j = 0; j < ds.d; j++) {
        diff = ds.coord(p, j) - centroids[c * ds.d + j];
        dist += diff * diff;
      }
      if (dist < bestDist) {
        best = c;
        bestDist = dist;
      }
    }
    if (best != labels[p]) {
      changes++;
      labels[p] = best;
    }
    for (int j = 0; j < ds.d; j++) {
      sums[best * ds.d + j] += ds.coord(p, j);
    }
    count[best]++;
  }
  return changes;
}
void change_centroids(const Dataset &ds, const std::vector<double> &sums,
                      const std::vector<int> &count,
                      std::vector<double> &centroids) {
  for (int c = 0; c < ds.k; c++) {
    if (count[c] == 0)
      continue;
    for (int j = 0; j < ds.d; j++) {
      centroids[c * ds.d + j] = sums[c * ds.d + j] / count[c];
    }
  }
}
void print_changes(int changes, int iteration) {
  printf("iteration:    %d,  changes:   %d\n", iteration, changes);
  fflush(stdout);
}

} // namespace Cpu
#include "cpu.h"
#include <cmath>
#include <vector>
namespace Cpu {
constexpr int ITERS = 100;
Result kmeansCpu(const Dataset &ds) {
  Result r = Result(ds.k * ds.d, ds.N);
  r.fill_centers(ds);
  std::vector<double> sums = std::vector<double>(ds.k * ds.d, 0.0);
  std::vector<int> count = std::vector<int>(ds.k, 0);
  for (int i = 0; i < ITERS; i++) {
    auto changes = Iteration(r.centers, r.labels, ds, sums, count);
    if (changes == 0)
      break;
  }
  return r;
}

int Iteration(std::vector<double> &centroids, std::vector<int> &labels,
              const Dataset &ds, std::vector<double> &sums,
              std::vector<int> count) {
  int changes = 0;
  sums.clear();
  count.clear();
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
      if (diff < bestDist) {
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
} // namespace Cpu
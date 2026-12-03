#include "cpu.h"
#include "common/result.h"
#include "common/selector.h"
#include <cmath>
#include <cstdio>
#include <vector>
namespace Cpu {
template <int D>
int iteration(std::vector<double> &centroids, std::vector<int> &labels,
              const Dataset &ds, std::vector<double> &sums,
              std::vector<int> &count) {
  int changes = 0;
  std::fill(sums.begin(), sums.end(), 0.0);
  std::fill(count.begin(), count.end(), 0);
  for (int p = 0; p < ds.N; p++) {
    double x[D];
    for (int j = 0; j < D; j++)
      x[j] = ds.coord(p, j);
    int best = 0;
    double bestDist = INFINITY;
    for (int c = 0; c < ds.k; c++) {
      double dist = 0.0;
      double diff;
      for (int j = 0; j < D; j++) {
        diff = x[j] - centroids[c * D + j];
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
    for (int j = 0; j < D; j++) {
      sums[best * D + j] += x[j];
    }
    count[best]++;
  }
  return changes;
}
template <int D>
Result kmeansCpuGeneric(const Dataset &ds,
                        const std::vector<double> &init_centers) {
  Result r = Result(ds.k * D, ds.N);
  r.centers = init_centers;
  std::vector<double> sums = std::vector<double>(ds.k * D, 0.0);
  std::vector<int> count = std::vector<int>(ds.k, 0);
  for (int i = 0; i < ITERS; i++) {
    auto changes = iteration<D>(r.centers, r.labels, ds, sums, count);
    change_centroids(ds, sums, count, r.centers);
    print_changes(changes, i);
    if (changes == 0)
      break;
  }
  return r;
}
Result kmeansCpu(const Dataset &ds, const std::vector<double> &init_centers) {
  Result r(0, 0);
  // r.centers = init_centers;
  select_d<max_d>(ds.d, [&](auto dim) {
    constexpr int D = decltype(dim)::value;
    r = kmeansCpuGeneric<D>(ds, init_centers);
  });
  return r;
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
  printf("iteration: %5d,  changes: %10d\n", iteration, changes);
  fflush(stdout);
}

} // namespace Cpu
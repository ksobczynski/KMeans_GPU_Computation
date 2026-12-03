#include "kmeans/init.h"
#include <limits>
#include <random>
namespace Init {
std::vector<double> initFirstK(const Dataset &ds) {
  std::vector<double> centers = std::vector<double>(ds.k * ds.d);
  for (int c = 0; c < ds.k; c++) {
    for (int j = 0; j < ds.d; j++) {
      centers[c * ds.d + j] = ds.coord(c, j);
    }
  }
  return centers;
}

void copy_point(const Dataset &ds, int p, int c, std::vector<double> &centers) {
  for (int j = 0; j < ds.d; j++)
    centers[(std::size_t)c * ds.d + j] = ds.coord(p, j);
}
std::vector<double> initKmeansPP(const Dataset &ds, unsigned seed) {
  const int N = ds.N, d = ds.d, k = ds.k;
  std::vector<double> centers((std::size_t)k * d);
  std::vector<double> D2(N, std::numeric_limits<double>::infinity());
  std::mt19937_64 rng(seed);

  int chosen = std::uniform_int_distribution<int>(0, N - 1)(rng);
  copy_point(ds, chosen, 0, centers);
  for (int c = 1; c < k; c++) {
    const double *last = &centers[(std::size_t)(c - 1) * d];
    double S = 0.0;
    for (int i = 0; i < N; i++) {
      double dist = 0.0;
      for (int j = 0; j < d; j++) {
        double diff = ds.coord(i, j) - last[j];
        dist += diff * diff;
      }
      if (dist < D2[i])
        D2[i] = dist;
      S += D2[i];
    }
    if (S == 0.0) {
      chosen = std::uniform_int_distribution<int>(0, N - 1)(rng);
    } else {
      double r = std::uniform_real_distribution<double>(0.0, S)(rng);
      double cum = 0.0;
      for (int i = 0; i < N; i++) {
        if (D2[i] == 0.0)
          continue;
        chosen = i;
        cum += D2[i];
        if (cum > r)
          break;
      }
    }
    copy_point(ds, chosen, c, centers);
  }
  return centers;
}
} // namespace Init
#include "dataset.h"
#include <cstdio>
#include <vector>
#pragma once
struct Result {
  std::vector<double> centers;
  std::vector<int> labels;
  Result(std::size_t n_centers, std::size_t n_labels) {
    centers = std::vector<double>(n_centers);
    labels = std::vector<int>(n_labels, 0);
  }
  // void fill_centers(const Dataset &ds) {
  //   for (int c = 0; c < ds.k; c++) {
  //     for (int j = 0; j < ds.d; j++) {
  //       centers[c * ds.d + j] = ds.coord(c, j);
  //     }
  //   }
  // }
};

inline double calculate_inertia(const Dataset &ds, const Result &r,
                                std::vector<double> &inertias) {
  inertias.assign(ds.k, 0.0);
  for (int j = 0; j < ds.d; j++) {
    for (int i = 0; i < ds.N; i++) {
      int c = r.labels[i];
      double diff = ds.coord(i, j) - r.centers[(std::size_t)c * ds.d + j];
      inertias[c] += diff * diff;
    }
  }
  double total = 0.0;
  for (int c = 0; c < ds.k; c++)
    total += inertias[c];
  return total;
};

inline void print_inertias(double total, const std::vector<double> &inertias) {
  printf("Inertia (total): %.6f\n", total);
  for (std::size_t c = 0; c < inertias.size(); c++) {
    double percent = total > 0.0 ? 100.0 * inertias[c] / total : 0.0;
    printf("  cluster %2zu: %.6f (%5.2f%%)\n", c, inertias[c], percent);
  }
}

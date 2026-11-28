#include "dataset.h"
#include <vector>
struct Result {
  std::vector<double> centers;
  std::vector<int> labels;
  Result(std::size_t n_centers, std::size_t n_labels) {
    centers = std::vector<double>(n_centers);
    labels = std::vector<int>(n_labels, -1);
  }
  Result();
  void fill_centers(const Dataset &ds) {
    for (int c = 0; c < ds.k; c++) {
      for (int j = 0; j < ds.d; j++) {
        centers[c * ds.d + j] = ds.coord(c, j);
      }
    }
  }
};
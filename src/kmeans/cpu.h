#include "../common/dataset.h"
#include "../common/result.h"
#pragma once

namespace Cpu {
Result kmeansCpu(const Dataset &ds, const std::vector<double> &init_centers);
// template <int D>
// Result kmeansCpuGeneric(const Dataset &,
//                         const std::vector<double> &init_centers);
// template <int D>
// int iteration(std::vector<double> &centroids, std::vector<int> &labels,
//               const Dataset &ds, std::vector<double> &sums,
//               std::vector<int> &count);
void change_centroids(const Dataset &ds, const std::vector<double> &sums,
                      const std::vector<int> &count,
                      std::vector<double> &centroids);
void print_changes(int changes, int iteration);
} // namespace Cpu
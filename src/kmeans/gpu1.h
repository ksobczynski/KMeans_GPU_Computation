#pragma once
#include "common/result.h"
namespace Gpu1 {
Result kmeansGpu1(const Dataset &ds, const std::vector<double> &init_centers);
// template <int D>
// Result kmeansGpuGeneric(const Dataset &ds,
//                         const std::vector<double> &init_centers);
// void gpu1_kernel(double *data, int N, int d, int k);
} // namespace Gpu1
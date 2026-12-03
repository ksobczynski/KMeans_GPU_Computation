#pragma once
#include "common/result.h"
namespace Gpu2 {
Result kmeansGpu2(const Dataset &ds, const std::vector<double> &init_centers);
// template <int D>
// Result kmeansGpuGeneric(const Dataset &ds,
//                         const std::vector<double> &init_centers);

} // namespace Gpu2
#pragma once
#include "common/result.h"
namespace Gpu1 {
Result kmeansGpu1(const Dataset &ds);
// void gpu1_kernel(double *data, int N, int d, int k);
} // namespace Gpu1
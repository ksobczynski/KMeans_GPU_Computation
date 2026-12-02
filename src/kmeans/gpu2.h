#pragma once
#include "common/result.h"
namespace Gpu2 {
Result kmeansGpu2(const Dataset &ds);
template <int D> Result kmeansGpuGeneric(const Dataset &ds);

} // namespace Gpu2
#pragma once
#include "../common/dataset.h"
#include <vector>

namespace Init {
std::vector<double> initFirstK(const Dataset &ds);
std::vector<double> initKmeansPP(const Dataset &ds, unsigned seed);

} // namespace Init
#include "../common/dataset.h"
#include "../common/result.h"

namespace Cpu {
Result kmeansCpu(const Dataset &ds);
int Iteration(std::vector<double> &centroids, std::vector<int> &labels,
              const Dataset &ds, std::vector<double> &sums,
              std::vector<int> count);
} // namespace Cpu
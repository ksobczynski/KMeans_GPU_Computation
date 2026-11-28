#include "reader.h"
#include <stdexcept>

namespace Reader {
std::vector<double> parseText(FILE *f, int &N, int &d, int &k) {
  if (fscanf(f, "%d %d %d", &N, &d, &k) != 3) {
    throw std::runtime_error("Wrong data format\n");
  }
  if (!isDataValid(N, d, k))
    throw std::runtime_error("Data out of restricted range\n");
  std::vector<double> data(static_cast<size_t>(N) * d);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < d; ++j)
      if (fscanf(f, "%lf", &data.at(j * N + i)) != 1)
        throw std::runtime_error("Wrong point data\n");
  return data;
}

bool isDataValid(int N, int d, int k) {
  return N > 0 && N <= 50000000 && d >= 1 && d <= 20 && k >= 2 && k <= 20 &&
         k <= N;
}

} // namespace Reader
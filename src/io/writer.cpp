#include "common/result.h"
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace Writer {
void writeToFile(const char *path, const Result &rs, const Dataset &ds) {
  FILE *f = fopen(path, "w");
  if (!f)
    throw std::runtime_error(std::string("Cannot open output file '") + path +
                             "': " + strerror(errno));

  for (int c = 0; c < ds.k; c++) {
    for (int j = 0; j < ds.d; j++)
      fprintf(f, j == 0 ? "%f" : " %f", rs.centers[c * ds.d + j]);
    fprintf(f, "\n");
  }

  int next_percent = 10;
  for (int p = 0; p < ds.N; p++) {
    fprintf(f, "%d\n", rs.labels[p]);
    while (next_percent <= 100 &&
           (long long)(p + 1) * 100 >= (long long)next_percent * ds.N) {
      printf("  %d%%\n", next_percent);
      fflush(stdout);
      next_percent += 10;
    }
  }

  bool write_failed = ferror(f);
  if (fclose(f) != 0 || write_failed)
    throw std::runtime_error(std::string("Error writing output file '") + path +
                             "': " + strerror(errno));
}
} // namespace Writer
#include "reader.h"
#include <algorithm>
#include <cstdio>
#include <stdexcept>

static void printDataInfo(const Dataset &ds, DataFormat format) {
  printf("  data format:          %s\n"
         "  data type:            double\n"
         "  number of points:     %d\n"
         "  number of dimensions: %d\n"
         "  number of clusters:   %d\n",
         format == DataFormat::Bin ? "binary" : "text", ds.N, ds.d, ds.k);
  fflush(stdout);
}
namespace Reader {
std::vector<double> parseText(FILE *f, int &N, int &d, int &k) {
  if (fscanf(f, "%d %d %d", &N, &d, &k) != 3) {
    throw std::runtime_error("Wrong data format");
  }
  if (!isDataValid(N, d, k))
    throw std::runtime_error("Data out of restricted range");
  std::vector<double> data(static_cast<size_t>(N) * d);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < d; ++j)
      if (fscanf(f, "%lf", &data.at(j * N + i)) != 1)
        throw std::runtime_error("Wrong point data");
  return data;
}

Dataset readText(FILE *f) {
  Dataset ds;
  if (fscanf(f, "%d %d %d", &ds.N, &ds.d, &ds.k) != 3) {
    throw std::runtime_error("Wrong data format");
  }

  if (!isDataValid(ds.N, ds.d, ds.k))
    throw std::runtime_error("Data out of restricted range");
  ds.data = std::vector<double>(static_cast<size_t>(ds.N) * ds.d);

  int next = 10;
  int percent;

  for (int i = 0; i < ds.N; ++i) {
    for (int j = 0; j < ds.d; ++j) {
      if (fscanf(f, "%lf", &ds.data[(size_t)j * ds.N + i]) != 1)
        throw std::runtime_error("Wrong point data");
    }
    percent = 100 * (i + 1) / ds.N;
    while (percent >= next) {
      printf("  %d%%\n", next);
      fflush(stdout);
      next += 10;
    }
  }

  return ds;
}

Dataset readBinary(FILE *f) {
  Dataset ds;
  int header[3];
  if (fread(header, sizeof(int), 3, f) != 3)
    throw std::runtime_error("Error while reading file header");

  ds.N = header[0];
  ds.d = header[1];
  ds.k = header[2];

  if (!isDataValid(ds.N, ds.d, ds.k))
    throw std::runtime_error("Data out of restricted range");

  ds.data = std::vector<double>(static_cast<size_t>(ds.N) * ds.d);
  constexpr int CHUNK = 1 << 20;
  std::vector<double> buf(CHUNK * ds.d);

  int next = 10;

  for (int start = 0; start < ds.N; start += CHUNK) {
    size_t count = std::min(CHUNK, ds.N - start);

    if (fread(buf.data(), sizeof(double), count * ds.d, f) != count * ds.d)
      throw std::runtime_error("Error while reading data from a file");

    for (size_t p = 0; p < count; p++) {
      for (int j = 0; j < ds.d; j++) {
        ds.data[j * ds.N + (start + p)] = buf[p * ds.d + j];
      }
    }

    int percent = 100 * (start + count) / ds.N;

    while (percent >= next) {
      printf("  %d%%\n", next);
      fflush(stdout);
      next += 10;
    }
  }
  return ds;
}

bool isDataValid(int N, int d, int k) {
  return N > 0 && N <= 50000000 && d >= 1 && d <= 20 && k >= 2 && k <= 20 &&
         k <= N;
}

Dataset readFile(const char *path, DataFormat format) {
  FILE *f = fopen(path, format == DataFormat::Bin ? "rb" : "r");
  if (!f)
    throw std::runtime_error("Could not find or read from input file");
  Dataset ds = format == DataFormat::Bin ? readBinary(f) : readText(f);
  fclose(f);
  printDataInfo(ds, format);
  return ds;
}

} // namespace Reader
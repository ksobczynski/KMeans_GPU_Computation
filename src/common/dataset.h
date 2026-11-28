#include <vector>
#pragma once
enum class DataFormat { Txt, Bin };
enum class Method { Cpu, Gpu1, Gpu2 };
class Dataset {
public:
  int N;
  int d;
  int k;
  std::vector<double> data;
  double coord(int c, int j) const { return data[(std::size_t)j * N + c]; }
};
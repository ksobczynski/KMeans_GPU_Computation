#include <cstdlib>
#include <vector>
#pragma once
enum class DataFormat { Txt, Bin };
enum class Method { Cpu, Gpu1, Gpu2 };
constexpr int max_d = 20;
constexpr int max_k = 20;
constexpr int max_N = 50000000;
constexpr int ITERS = 100;

class Dataset {
public:
  int N;
  int d;
  int k;
  std::vector<double> data;
  double coord(int c, int j) const { return data[(std::size_t)j * N + c]; }
};
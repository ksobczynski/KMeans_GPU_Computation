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
};
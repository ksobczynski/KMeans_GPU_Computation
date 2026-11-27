#pragma once
#include <iostream>
#include <vector>

namespace Reader {
std::vector<double> parseText(FILE *f, int &N, int &d, int &k);
std::vector<double> parseBinary(FILE *f, int &N, int &d, int &k);
bool isDataValid(int N, int d, int k);
} // namespace Reader
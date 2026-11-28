#pragma once
#include "../common/dataset.h"
#include <iostream>
#include <vector>

namespace Reader {
Dataset readText(FILE *f);
Dataset readBinary(FILE *f);
Dataset readFile(const char *path, DataFormat format);
bool isDataValid(int N, int d, int k);

} // namespace Reader
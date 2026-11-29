#pragma once

#include "common/result.h"
#include <cstdio>
namespace Writer {
void writeToFile(const char *path, const Result &rs, const Dataset &ds);
}
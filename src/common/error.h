#pragma once
#include <cstdio>
#include <cuda_runtime.h>
#include <stdexcept>
#define CUDA_CHECK(f)                                                          \
  do {                                                                         \
    cudaError_t err_ = (f);                                                    \
    if (err_ != cudaSuccess) {                                                 \
      fprintf(stderr, "%s:%d: error: %s returned %s\n", __FILE__, __LINE__,    \
              #f, cudaGetErrorName(err_));                                     \
      throw std::runtime_error("Cuda Function Failed");                        \
    }                                                                          \
  } while (0)

#pragma once
#include "common/error.h"

template <typename T> class GpuBuffer {
private:
  T *data_ = nullptr;
  size_t count_ = 0;

public:
  explicit GpuBuffer(size_t count) {
    CUDA_CHECK(cudaMalloc(&data_, count * sizeof(T)));
    count_ = count;
  }
  GpuBuffer operator=(GpuBuffer &other) = delete;
  GpuBuffer(GpuBuffer &other) = delete;
  ~GpuBuffer() { cudaFree(data_); }
  T *data() { return data_; }
  size_t count() const { return count_; }
};
#include "common/dataset.h"
#include "common/error.h"
#include "common/gpu_buffer.h"
#include "common/result.h"
#include "common/timer.h"
#include "gpu1.h"
#include "kmeans/cpu.h"
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace Gpu1 {
__constant__ double centroids[max_d * max_k];
constexpr int threads_per_block = 256;

__device__ bool single_point(int idx, double *data, int &label, int N, int d,
                             int k, double *sums, int *count) {
  int best = 0;
  double bestDist = INFINITY;
  for (int c = 0; c < k; c++) {
    double dist = 0.0;
    double diff;
    for (int j = 0; j < d; j++) {
      diff = data[j * N + idx] - centroids[c * d + j];
      dist += diff * diff;
    }
    if (dist < bestDist) {
      best = c;
      bestDist = dist;
    }
  }
  for (int j = 0; j < d; j++) {
    atomicAdd(&sums[best * d + j], data[j * N + idx]);
  }
  atomicAdd(&count[best], 1);
  if (label != best) {
    label = best;
    return true;
  }

  return false;
}
__global__ void gpu1_kernel(double *data, int *labels, int N, int d, int k,
                            double *sums, int *count, int *changes) {
  int stride = gridDim.x * blockDim.x;
  int startIdx = blockDim.x * blockIdx.x + threadIdx.x;
  for (int i = startIdx; i < N; i += stride) {
    if (single_point(i, data, labels[i], N, d, k, sums, count))
      atomicAdd(changes, 1);
  }
}
Result kmeansGpu1(const Dataset &ds) {

  CUDA_CHECK(cudaFree(0));

  GpuBuffer<double> d_buf(ds.N * ds.d);
  GpuBuffer<int> d_labels(ds.N);

  Result r = Result(ds.k * ds.d, ds.N);
  Timer t("Host to device copying");
  CUDA_CHECK(cudaMemcpy(d_buf.data(), ds.data.data(),
                        d_buf.count() * sizeof(double),
                        cudaMemcpyHostToDevice));
  r.fill_centers(ds);
  CUDA_CHECK(cudaMemcpyToSymbol(centroids, r.centers.data(),
                                (size_t)ds.d * ds.k * sizeof(double)));
  CUDA_CHECK(cudaMemset(d_labels.data(), 0, d_labels.count() * sizeof(int)));
  t.finish();
  int sm_count = 0;
  int blocks_per_sm = 0;
  int blocks = 0;

  CUDA_CHECK(
      cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm, gpu1_kernel, threads_per_block, 0));

  if (blocks_per_sm == 0)
    throw std::runtime_error("No space for blocks in gpu");
  blocks = sm_count * blocks_per_sm;

  blocks = std::min((threads_per_block - 1 + ds.N) / threads_per_block, blocks);

  GpuBuffer<double> d_sums(ds.k * ds.d);
  GpuBuffer<int> d_count(ds.k);
  GpuBuffer<int> d_changes(1);

  std::vector<double> sums = std::vector<double>(ds.k * ds.d);
  std::vector<int> count = std::vector<int>(ds.k);
  int changes = 0;
  t = Timer("Kmeans Algorithm");

  for (int i = 0; i < ITERS; i++) {
    CUDA_CHECK(cudaMemset(d_sums.data(), 0.0, ds.k * ds.d * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_count.data(), 0, ds.k * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_changes.data(), 0, 1 * sizeof(int)));

    gpu1_kernel<<<blocks, threads_per_block>>>(
        d_buf.data(), d_labels.data(), ds.N, ds.d, ds.k, d_sums.data(),
        d_count.data(), d_changes.data());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(sums.data(), d_sums.data(),
                          ds.k * ds.d * sizeof(double),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(count.data(), d_count.data(), ds.k * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&changes, d_changes.data(), 1 * sizeof(int),
                          cudaMemcpyDeviceToHost));
    Cpu::change_centroids(ds, sums, count, r.centers);
    CUDA_CHECK(cudaMemcpyToSymbol(centroids, r.centers.data(),
                                  ds.k * ds.d * sizeof(double)));
    Cpu::print_changes(changes, i);
    if (changes == 0)
      break;
  }
  t.finish();
  t = Timer("Copying D -> H");
  CUDA_CHECK(cudaMemcpyFromSymbol(r.centers.data(), centroids,
                                  ds.k * ds.d * sizeof(double)));
  CUDA_CHECK(cudaMemcpy(r.labels.data(), d_labels.data(), ds.N * sizeof(int),
                        cudaMemcpyDeviceToHost));
  t.finish();
  return r;
}

} // namespace Gpu1
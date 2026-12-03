#include "common/dataset.h"
#include "common/error.h"
#include "common/gpu_buffer.h"
#include "common/result.h"
#include "common/selector.h"
#include "common/timer.h"
#include "gpu1.h"
#include "kmeans/cpu.h"
#include <algorithm>
#include <stdexcept>

namespace Gpu1 {
__constant__ double centroids[max_d * max_k];
constexpr int threads_per_block = 256;

template <int D>
__device__ bool single_point(int idx, double *data, int &label, int N, int k,
                             double *sums, int *count) {
  int best = 0;
  double bestDist = INFINITY;
  double x[D];
  for (int j = 0; j < D; j++)
    x[j] = data[j * N + idx];
  for (int c = 0; c < k; c++) {
    double dist = 0.0;
    double diff;
    for (int j = 0; j < D; j++) {
      diff = x[j] - centroids[c * D + j];
      dist += diff * diff;
    }
    if (dist < bestDist) {
      best = c;
      bestDist = dist;
    }
  }
  for (int j = 0; j < D; j++) {
    atomicAdd(&sums[best * D + j], x[j]);
  }
  atomicAdd(&count[best], 1);
  if (label != best) {
    label = best;
    return true;
  }

  return false;
}
template <int D>
__global__ void gpu1_kernel(double *data, int *labels, int N, int k,
                            double *sums, int *count, int *changes) {
  __shared__ double s_sums[max_k * D];
  __shared__ int s_count[max_k];
  __shared__ int s_changes;
  if (threadIdx.x == 0)
    s_changes = 0;
  for (int i = threadIdx.x; i < k * D; i += blockDim.x) {
    s_sums[i] = 0.0;
  }
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    s_count[i] = 0;
  }
  __syncthreads();
  int stride = gridDim.x * blockDim.x;
  int startIdx = blockDim.x * blockIdx.x + threadIdx.x;
  for (int i = startIdx; i < N; i += stride) {
    if (single_point<D>(i, data, labels[i], N, k, s_sums, s_count))
      atomicAdd(&s_changes, 1);
  }
  __syncthreads();
  if (threadIdx.x == 0)
    atomicAdd(changes, s_changes);
  for (int i = threadIdx.x; i < k * D; i += blockDim.x) {
    atomicAdd(&sums[i], s_sums[i]);
  }
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    atomicAdd(&count[i], s_count[i]);
  }
}

__global__ void change_centroids_kernel(double *new_centroids, double *sums,
                                        int *count, int k, int d) {
  for (int i = threadIdx.x; i < k * d; i += blockDim.x) {
    int c = i / d;
    if (count[c] == 0)
      new_centroids[i] = centroids[i];
    else
      new_centroids[i] = sums[i] / count[c];
  }
}
template <int D>
Result kmeansGpuGeneric(const Dataset &ds,
                        const std::vector<double> &init_centers) {
  GpuBuffer<double> d_buf(ds.N * ds.d);
  GpuBuffer<int> d_labels(ds.N);
  Result r = Result(ds.k * ds.d, ds.N);

  Timer t("Host to device copying");
  CUDA_CHECK(cudaMemcpy(d_buf.data(), ds.data.data(),
                        d_buf.count() * sizeof(double),
                        cudaMemcpyHostToDevice));
  // r.fill_centers(ds);
  CUDA_CHECK(cudaMemcpyToSymbol(centroids, init_centers.data(),
                                (size_t)ds.d * ds.k * sizeof(double)));
  CUDA_CHECK(cudaMemset(d_labels.data(), 0, d_labels.count() * sizeof(int)));
  t.finish();
  int sm_count = 0;
  int blocks_per_sm = 0;
  int blocks = 0;

  CUDA_CHECK(
      cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm, gpu1_kernel<D>, threads_per_block, 0));

  if (blocks_per_sm == 0)
    throw std::runtime_error("No space for blocks in gpu");
  blocks = sm_count * blocks_per_sm;

  blocks = std::min((threads_per_block - 1 + ds.N) / threads_per_block, blocks);

  GpuBuffer<double> d_sums(ds.k * ds.d);
  GpuBuffer<int> d_count(ds.k);
  GpuBuffer<int> d_changes(1);
  GpuBuffer<double> d_new_centroids(ds.k * ds.d);

  int changes = 0;
  t = Timer("Kmeans Algorithm");

  for (int i = 0; i < ITERS; i++) {
    CUDA_CHECK(cudaMemset(d_sums.data(), 0, ds.k * ds.d * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_count.data(), 0, ds.k * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_changes.data(), 0, 1 * sizeof(int)));

    gpu1_kernel<D><<<blocks, threads_per_block>>>(
        d_buf.data(), d_labels.data(), ds.N, ds.k, d_sums.data(),
        d_count.data(), d_changes.data());
    CUDA_CHECK(cudaGetLastError());

    change_centroids_kernel<<<1, threads_per_block>>>(
        d_new_centroids.data(), d_sums.data(), d_count.data(), ds.k, ds.d);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyToSymbol(centroids, d_new_centroids.data(),
                                  ds.k * ds.d * sizeof(double), 0,
                                  cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(&changes, d_changes.data(), 1 * sizeof(int),
                          cudaMemcpyDeviceToHost));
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

Result kmeansGpu1(const Dataset &ds, const std::vector<double> &init_centers) {

  Result r(0, 0);
  // r.centers = init_centers;
  select_d<max_d>(ds.d, [&](auto dim) {
    constexpr int D = decltype(dim)::value;
    r = kmeansGpuGeneric<D>(ds, init_centers);
  });
  return r;
}

} // namespace Gpu1
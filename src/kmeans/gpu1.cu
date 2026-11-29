#include "common/error.h"
#include "common/gpu_buffer.h"
#include "common/result.h"
#include "common/timer.h"
#include "gpu1.h"

namespace Gpu1 {
__constant__ double centroids[max_d * max_k];

Result kmeansGpu1(const Dataset &ds) {
  GpuBuffer<double> d_buf(ds.N * ds.d);
  GpuBuffer<int> d_labels(ds.N);
  GpuBuffer<int> d_changes(1);

  CUDA_CHECK(cudaFree(0));

  Result r = Result(ds.k * ds.d, ds.N);
  Timer t("Host to device copying");
  CUDA_CHECK(cudaMemcpy(d_buf.data(), ds.data.data(),
                        d_buf.count() * sizeof(double),
                        cudaMemcpyHostToDevice));
  r.fill_centers(ds);
  CUDA_CHECK(cudaMemcpyToSymbol(centroids, r.centers.data(),
                                (size_t)ds.d * ds.k * sizeof(double)));
  CUDA_CHECK(cudaMemset(d_labels.data(), 0, d_labels.count()));
  CUDA_CHECK(cudaMemset(d_changes.data(), 1, d_changes.count()));
  t.finish();

  t = Timer("Device to host copying");

  CUDA_CHECK(cudaMemcpy(r.labels.data(), d_labels.data(), ds.N,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpyFromSymbol(r.centers.data(), centroids, ds.N));
  t.finish();
  return r;
}
__global__ void gpu1_kernel(double *data, int N, int d, int k) {}
} // namespace Gpu1
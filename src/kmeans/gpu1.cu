#include "common/error.h"
#include "common/gpu_buffer.h"
#include "common/result.h"
#include "common/timer.h"
#include "gpu1.h"

namespace Gpu1 {
constexpr size_t max_d = 20;
constexpr size_t max_k = 20;
__constant__ double centroids[max_d * max_k];

Result kmeansGpu1(const Dataset &ds) {
  GpuBuffer<double> d_buf(ds.N * ds.d);
  Result r = Result(ds.k * ds.d, ds.N);
  Timer t("Host to device copying");
  CUDA_CHECK(cudaMemcpy(d_buf.data(), ds.data.data(),
                        d_buf.count() * sizeof(double),
                        cudaMemcpyHostToDevice));
  r.fill_centers(ds);
  CUDA_CHECK(cudaMemcpyToSymbol(centroids, r.centers.data(),
                                (size_t)ds.d * ds.k * sizeof(double)));
  t.finish();
  return r;
}
__global__ void gpu1_kernel(double *data, int N, int d, int k) {}
} // namespace Gpu1
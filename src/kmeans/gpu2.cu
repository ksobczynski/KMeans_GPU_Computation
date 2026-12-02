#include "common/dataset.h"
#include "common/error.h"
#include "common/result.h"
#include "common/timer.h"
#include "kmeans/cpu.h"
#include "kmeans/gpu2.h"
#include <cstring>
#include <thrust/device_vector.h>
#include <thrust/inner_product.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <vector>

namespace Gpu2 {
__constant__ double centroids[max_d * max_k];
struct AssignLabel {
  const double *data;
  int N, k, d;

  __device__ int operator()(int i) const {
    int best = 0;
    double bestDist = INFINITY;
    for (int c = 0; c < k; c++) {
      double dist = 0.0;
      double diff;
      for (int j = 0; j < d; j++) {
        diff = data[j * N + i] - centroids[c * d + j];
        dist += diff * diff;
      }
      if (dist < bestDist) {
        best = c;
        bestDist = dist;
      }
    }
    return best;
  }
};

struct UpdateCentroids {
  const int *keys_out;
  const double *sums;
  const int *counts;
  double *centroids;
  int d, k;
  __device__ void operator()(int t) const {
    int g = t / d;
    int j = t % d;
    int c = keys_out[g];
    centroids[c * d + j] = sums[j * k + g] / counts[g];
  }
};
void iteration(const thrust::device_vector<double> &d_data,
               thrust::device_vector<int> &new_labels, int N, int d, int k) {
  thrust::counting_iterator<int> first(0);
  auto last = first + N;
  AssignLabel al{};
  al.N = N;
  al.d = d;
  al.k = k;
  al.data = thrust::raw_pointer_cast(d_data.data());

  thrust::transform(thrust::device, first, last, new_labels.begin(), al);
}

int data_changes(const thrust::device_vector<int> &d_labels,
                 const thrust::device_vector<int> &new_labels) {
  return thrust::inner_product(d_labels.begin(), d_labels.end(),
                               new_labels.begin(), 0, thrust::plus<int>(),
                               thrust::not_equal_to<int>());
}
void new_centroids(const thrust::device_vector<double> &d_data,
                   thrust::device_vector<double> &d_centroids,
                   thrust::device_vector<int> &keys, int N, int d, int k) {
  thrust::device_vector<int> index(N);
  thrust::sequence(index.begin(), index.end());
  thrust::sort_by_key(keys.begin(), keys.end(), index.begin());
  thrust::device_vector<int> keys_out(k);
  thrust::device_vector<double> sums_out(d * k);
  thrust::device_vector<int> counts(k);
  //   thrust::device_vector<double> d_centroids(k * d);

  for (int j = 0; j < d; j++) {
    auto vals = thrust::make_permutation_iterator(
        thrust::device_pointer_cast(d_data.data()) + j * N, index.begin());
    thrust::reduce_by_key(keys.begin(), keys.end(), vals, keys_out.begin(),
                          sums_out.begin() + j * k);
  }
  auto ends = thrust::reduce_by_key(keys.begin(), keys.end(),
                                    thrust::make_constant_iterator(1),
                                    keys_out.begin(), counts.begin());
  int groups = ends.first - keys_out.begin();
  thrust::counting_iterator<int> first(0);

  thrust::for_each(thrust::device, first, first + groups * d,
                   UpdateCentroids{thrust::raw_pointer_cast(keys_out.data()),
                                   thrust::raw_pointer_cast(sums_out.data()),
                                   thrust::raw_pointer_cast(counts.data()),
                                   thrust::raw_pointer_cast(d_centroids.data()),
                                   d, k});
  CUDA_CHECK(cudaMemcpyToSymbol(
      centroids, thrust::raw_pointer_cast(d_centroids.data()),
      k * d * sizeof(double), 0, cudaMemcpyDeviceToDevice));
}
Result kmeansGpu2(const Dataset &ds) {
  Timer t("Copying Data in GPU2");
  thrust::device_vector<double> d_data(ds.data.begin(), ds.data.end());
  thrust::device_vector<int> d_labels(ds.N, 0);
  thrust::device_vector<int> new_labels(ds.N, 0);
  thrust::device_vector<int> keys(ds.N, 0);

  std::vector<double> h_centroids(ds.k * ds.d);
  for (int c = 0; c < ds.k; c++)
    for (int j = 0; j < ds.d; j++)
      h_centroids[c * ds.d + j] = ds.data[j * ds.N + c];

  thrust::device_vector<double> d_centroids(h_centroids.begin(),
                                            h_centroids.end());

  CUDA_CHECK(cudaMemcpyToSymbol(centroids, h_centroids.data(),
                                ds.k * ds.d * sizeof(double)));
  t.finish();
  t = Timer("GPU2 method - thrust");
  for (int i = 0; i < 100; i++) {
    iteration(d_data, new_labels, ds.N, ds.d, ds.k);
    int changes = data_changes(d_labels, new_labels);
    d_labels.swap(new_labels);
    thrust::copy(d_labels.begin(), d_labels.end(), keys.begin());
    // thrust::copy(new_labels.begin(), new_labels.end(), keys.begin());
    new_centroids(d_data, d_centroids, keys, ds.N, ds.d, ds.k);
    Cpu::print_changes(changes, i);
    if (changes == 0)
      break;
  }
  t.finish();
  t = Timer("Copying data back to host");
  Result r(ds.d * ds.k, ds.N);
  CUDA_CHECK(cudaMemcpyFromSymbol(r.centers.data(), centroids,
                                  ds.d * ds.k * sizeof(double), 0,
                                  cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(r.labels.data(),
                        thrust::raw_pointer_cast(d_labels.data()),
                        ds.N * sizeof(int), cudaMemcpyDeviceToHost));
  t.finish();
  return r;
}
} // namespace Gpu2
#include "common/dataset.h"
#include "common/error.h"
#include "common/result.h"
#include "common/selector.h"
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

template <int D> struct AssignLabel {
  const double *data;
  int N, k;

  __device__ int operator()(int i) const {
    double x[D];
    for (int j = 0; j < D; j++)
      x[j] = data[j * N + i];
    int best = 0;
    double bestDist = INFINITY;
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

template <int D>
void iteration(const thrust::device_vector<double> &d_data,
               thrust::device_vector<int> &new_labels, int N, int k) {
  thrust::counting_iterator<int> first(0);
  auto last = first + N;
  AssignLabel<D> al{};
  al.N = N;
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
                   thrust::device_vector<int> &keys,
                   thrust::device_vector<int> &index,
                   thrust::device_vector<int> &keys_out,
                   thrust::device_vector<double> &sums_out,
                   thrust::device_vector<int> &counts, int N, int d, int k) {
  thrust::sequence(index.begin(), index.end());
  thrust::sort_by_key(keys.begin(), keys.end(), index.begin());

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

template <int D>
Result kmeansGpuGeneric(const Dataset &ds,
                        const std::vector<double> &init_centers) {
  Timer t("Host to device copying");
  thrust::device_vector<double> d_data(ds.data.begin(), ds.data.end());
  thrust::device_vector<int> d_labels(ds.N, 0);
  thrust::device_vector<int> new_labels(ds.N, 0);
  thrust::device_vector<int> keys(ds.N, 0);

  std::vector<double> h_centroids;
  h_centroids = init_centers;
  // for (int c = 0; c < ds.k; c++)
  //   for (int j = 0; j < D; j++)
  //     h_centroids[c * D + j] = ds.data[j * ds.N + c];

  thrust::device_vector<double> d_centroids(h_centroids.begin(),
                                            h_centroids.end());

  CUDA_CHECK(cudaMemcpyToSymbol(centroids, h_centroids.data(),
                                ds.k * D * sizeof(double)));

  thrust::device_vector<int> index(ds.N);
  thrust::device_vector<int> keys_out(ds.k);
  thrust::device_vector<double> sums_out(D * ds.k);
  thrust::device_vector<int> counts(ds.k);
  t.finish();
  t = Timer("Kmeans Algorithm");
  for (int i = 0; i < ITERS; i++) {
    iteration<D>(d_data, new_labels, ds.N, ds.k);
    int changes = data_changes(d_labels, new_labels);
    d_labels.swap(new_labels);
    thrust::copy(d_labels.begin(), d_labels.end(), keys.begin());
    // thrust::copy(new_labels.begin(), new_labels.end(), keys.begin());
    new_centroids(d_data, d_centroids, keys, index, keys_out, sums_out, counts,
                  ds.N, D, ds.k);
    Cpu::print_changes(changes, i);
    if (changes == 0)
      break;
  }
  t.finish();
  t = Timer("Copying D -> H");
  Result r(D * ds.k, ds.N);
  CUDA_CHECK(cudaMemcpyFromSymbol(r.centers.data(), centroids,
                                  D * ds.k * sizeof(double), 0,
                                  cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(r.labels.data(),
                        thrust::raw_pointer_cast(d_labels.data()),
                        ds.N * sizeof(int), cudaMemcpyDeviceToHost));
  t.finish();
  return r;
}

Result kmeansGpu2(const Dataset &ds, const std::vector<double> &init_centers) {

  Result r(ds.k * ds.d, ds.N);
  r.centers = init_centers;
  select_d<max_d>(ds.d, [&](auto dim) {
    constexpr int D = decltype(dim)::value;
    r = kmeansGpuGeneric<D>(ds, init_centers);
  });
  return r;
}
} // namespace Gpu2
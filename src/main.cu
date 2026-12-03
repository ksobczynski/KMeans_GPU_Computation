#include "common/dataset.h"
#include "common/error.h"
#include "common/result.h"
#include "common/timer.h"
#include "io/reader.h"
#include "io/writer.h"
#include "kmeans/cpu.h"
#include "kmeans/gpu1.h"
#include "kmeans/gpu2.h"
#include "kmeans/init.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>

static void usage(const char *prog) {
  fprintf(stderr,
          "Usage: %s data_format computation_method input_file output_file\n"
          "  data_format:        txt | bin\n"
          "  computation_method: gpu1 | gpu2 | cpu\n",
          prog);
}

static bool check_args(int argc, char **argv, DataFormat &format,
                       Method &method) {
  if (argc != 5) {
    fprintf(stderr, "Expected 4 arguments, got: '%d'\n", argc - 1);
    return false;
  }
  if (strcmp(argv[1], "txt") == 0)
    format = DataFormat::Txt;
  else if (strcmp(argv[1], "bin") == 0)
    format = DataFormat::Bin;
  else {
    fprintf(stderr, "Unknown data format: '%s'\n", argv[1]);
    return false;
  }

  if (strcmp(argv[2], "cpu") == 0)
    method = Method::Cpu;
  else if (strcmp(argv[2], "gpu1") == 0)
    method = Method::Gpu1;
  else if (strcmp(argv[2], "gpu2") == 0)
    method = Method::Gpu2;
  else {
    fprintf(stderr, "Unknown computation method: '%s'\n", argv[2]);
    return false;
  }
  return true;
}

int main(int argc, char **argv) {

  DataFormat format;
  Method method;
  if (!check_args(argc, argv, format, method)) {
    usage(argv[0]);
    return EXIT_FAILURE;
  }
  const char *input_file = argv[3];
  const char *output_file = argv[4];

  try {
    Timer t("Reading Data");
    Dataset ds = Reader::readFile(input_file, format);
    t.finish();
    Result r(0, 0);

    t = Timer("Initialization");
    std::vector<double> init_centers;
#ifdef KMEANSPP
    constexpr unsigned SEED = 42;
    printf("Initialization: k-means++ (seed = %u)\n", SEED);
    init_centers = Init::initKmeansPP(ds, SEED);
#else
    printf("Initialization: first k points\n");
    init_centers = Init::initFirstK(ds);
#endif
    t.finish();
    switch (method) {
    case Method::Cpu: {

      Timer t("Kmeans CPU");
      r = Cpu::kmeansCpu(ds, init_centers);
      t.finish();
      break;
    }
    case Method::Gpu1: {
      Timer t("GPU INIT");
      CUDA_CHECK(cudaFree(0));
      t.finish();
      t = Timer("Kmeans GPU 1");
      r = Gpu1::kmeansGpu1(ds, init_centers);
      t.finish();
      break;
    }
    case Method::Gpu2: {
      Timer t("GPU INIT");
      CUDA_CHECK(cudaFree(0));
      t.finish();
      t = Timer("Kmeans GPU 2");
      r = Gpu2::kmeansGpu2(ds, init_centers);
      t.finish();
      break;
    }
    default:
      break;
    }
    t = Timer("Calculating inertia");
    std::vector<double> per_cluster;
    double inertia = calculate_inertia(ds, r, per_cluster);
    t.finish();
    print_inertias(inertia, per_cluster);

    t = Timer("Writing to output");
    Writer::writeToFile(output_file, r, ds);
    t.finish();

  } catch (const std::exception &e) {
    fprintf(stderr, "Error: %s\n", e.what());
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
#include "common/timer.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>

static void usage(const char *prog) {
  fprintf(stderr,
          "Usage: %s data_format computation_method input_file output_file\n"
          "  data_format:        txt | bin\n"
          "  computation_method: gpu1 | gpu2 | cpu\n",
          prog);
}
enum class DataFormat { Txt, Bin };
enum class Method { Cpu, Gpu1, Gpu2 };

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
  Timer t("Reading Data");
  try {

  } catch (const std::exception &e) {
    fprintf(stderr, "Error: %s\n", e.what());
    return EXIT_FAILURE;
  }
  t.finish();
  return EXIT_SUCCESS;
}
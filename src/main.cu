#include <cstdio>
#include <cstdlib>
#include <iostream>

static void usage(const char *prog) {
  fprintf(stderr,
          "Usage: %s data_format computation_method input_file output_file\n"
          "  data_format:        txt | bin\n"
          "  computation_method: gpu1 | gpu2 | cpu\n",
          prog);
}
enum DataFormat { txt, bin };
enum Method { cpu, gpu1, gpu2 };

static bool check_args(int argc, const char **argv, DataFormat &format,
                       Method &method) {
  if (argc != 5) {
    fprintf(stderr, "Not enough arguments!");
    return false;
  }
  if (strcmp(argv[1], "txt") == 0)
    format = DataFormat::txt;
  else if (strcmp(argv[1], "bin") == 0)
    format = DataFormat::bin;
  else {
    fprintf(stderr, "Unknown data format: %s", argv[1]);
    return false;
  }

  if (strcmp(argv[2], "cpu") == 0)
    method = Method::cpu;
  else if (strcmp(argv[2], "gpu1") == 0)
    method = Method::gpu1;
  else if (strcmp(argv[2], "gpu2") == 0)
    method = Method::gpu2;
  else {
    fprintf(stderr, "Unknown computation method: %s", argv[2]);
    return false;
  }
  return true;
}
int main(int argc, const char **argv) {
  DataFormat format;
  Method method;
  if (!check_args(argc, argv, format, method)) {
    usage(argv[0]);
    return EXIT_FAILURE;
  }
}
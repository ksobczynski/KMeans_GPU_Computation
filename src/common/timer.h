#pragma once
#include <chrono>
#include <cstdio>

class Timer {
private:
  std::chrono::steady_clock::time_point start;
  //   std::chrono::steady_clock::time_point end;
  const char *method_;

public:
  Timer(const char *method) {
    method_ = method;
    start = std::chrono::steady_clock::now();
    printf("\n%s\n", method_);

    fflush(stdout);
  }
  void finish() {
    std::chrono::steady_clock::time_point end =
        std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    printf("%s ran for: %.1f ms\n\n", method_, ms);
    fflush(stdout);
  }
};

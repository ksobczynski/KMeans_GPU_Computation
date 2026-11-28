
#include <chrono>
#include <cstring>
#include <stdio.h>
class Timer {
private:
  std::chrono::steady_clock::time_point start;
  std::chrono::steady_clock::time_point end;
  char *method_;

public:
  Timer(const char *method) {
    std::strcpy(method_, method);
    start = std::chrono::steady_clock::now();
  }

  void finish() {
    end = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    printf("%s ran for: %.1f ms\n", method_, ms);
  }
};
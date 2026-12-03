SRCS = $(shell find src -name '*.cu' -o -name '*.cpp')
HDRS = $(shell find src -name '*.h')
NVCCFLAGS = -O3 -std=c++17 -arch=sm_75 -Isrc -Xcompiler -Wall,-Wextra

.PHONY: all clean

all: KMeans KMeanspp

KMeans: $(SRCS) $(HDRS)
	nvcc $(NVCCFLAGS) -o $@ $(SRCS)
KMeanspp: $(SRCS) $(HDRS)
  nvcc $(NVCCFLAGS) -DKMEANSPP -o $@ $(SRCS)
clean:
	rm -f KMeans KMeanspp
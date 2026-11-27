SRCS = $(shell find src -name '*.cu' -o -name '*.cpp')
HDRS = $(shell find src -name '*.h')

KMeans: $(SRCS) $(HDRS)
	nvcc -O3 -std=c++17 -arch=sm_75 -Isrc -Xcompiler -Wall,-Wextra -o KMeans $(SRCS)

clean:
	rm -f KMeans
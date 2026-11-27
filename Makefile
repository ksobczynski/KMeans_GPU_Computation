NVCC      = nvcc
ARCH      = -arch=sm_75 # dla gpunode3
SRC       = src
NVFLAGS   = -O3 -std=c++17 $(ARCH) -I$(SRC) -I$(SRC)/parsing -Xcompiler -Wall,-Wextra

SRCS_CU   = $(SRC)/main.cu
SRCS_CPP  = $(SRC)/parsing/parsing.cpp
OBJS      = $(SRCS_CU:.cu=.o) $(SRCS_CPP:.cpp=.o)

.PHONY: all clean
all: KMeans

KMeans: $(OBJS)
	$(NVCC) $(NVFLAGS) -o $@ $^

%.o: %.cu
	$(NVCC) $(NVFLAGS) -c -o $@ $<

%.o: %.cpp
	$(NVCC) $(NVFLAGS) -c -o $@ $<

clean:
	rm -f KMeans $(OBJS)
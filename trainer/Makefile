LIBTORCH ?= $(abspath libtorch)
CUDA ?= /opt/cuda
CXXFLAGS = -O3 -march=native -std=c++20
TORCH = -isystem $(LIBTORCH)/include -isystem $(LIBTORCH)/include/torch/csrc/api/include -isystem $(CUDA)/include
LDLIBS = -L$(LIBTORCH)/lib -Wl,-rpath,$(LIBTORCH)/lib -Wl,--no-as-needed -ltorch_cuda -Wl,--as-needed -ltorch -ltorch_cpu -lc10 -lc10_cuda -l:libcudart.so.13

run: trainer data/ready
	./trainer

data/ready: build
	./build

build: build.cpp record.h binpack/*.h
	$(CXX) $(CXXFLAGS) build.cpp -o $@ -lpthread

kernels.o: kernels.cu
	$(CUDA)/bin/nvcc -O3 -arch=sm_120 -c kernels.cu -o $@

trainer: main.cpp model.h record.h kernels.o
	$(CXX) $(CXXFLAGS) $(TORCH) main.cpp kernels.o -o $@ $(LDLIBS)

.PHONY: run

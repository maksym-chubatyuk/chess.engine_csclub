CUDA ?= /opt/cuda
LIBTORCH ?= $(abspath libtorch)
CXXFLAGS = -O3 -march=native -std=c++20 -isystem $(LIBTORCH)/include -isystem $(LIBTORCH)/include/torch/csrc/api/include
LDLIBS = -L$(LIBTORCH)/lib -L$(CUDA)/lib64 -Wl,-rpath,$(LIBTORCH)/lib -Wl,-rpath,$(CUDA)/lib64 \
	-Wl,--no-as-needed -ltorch_cuda -Wl,--as-needed -ltorch -ltorch_cpu -lc10 -lcudart

run: trainer
	./trainer

trainer: main.cpp chess.h model.h f16_gemm.o
	$(CXX) $(CXXFLAGS) main.cpp f16_gemm.o -o $@ $(LDLIBS)

f16_gemm.o: f16_gemm.cu
	$(CUDA)/bin/nvcc -O3 -gencode=arch=compute_120a,code=sm_120a -c $< -o $@

.PHONY: run

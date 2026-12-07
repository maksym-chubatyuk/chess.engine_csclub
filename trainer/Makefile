LIBTORCH ?= $(abspath libtorch)
CXXFLAGS = -O3 -march=native -std=c++20
TORCH = -isystem $(LIBTORCH)/include -isystem $(LIBTORCH)/include/torch/csrc/api/include
LDLIBS = -L$(LIBTORCH)/lib -Wl,-rpath,$(LIBTORCH)/lib -Wl,--no-as-needed -ltorch_cuda -Wl,--as-needed -ltorch -ltorch_cpu -lc10

run: trainer data/ready
	./trainer

data/ready: build
	./build

build: build.cpp record.h binpack/*.h
	$(CXX) $(CXXFLAGS) build.cpp -o $@ -lpthread

trainer: main.cpp model.h record.h
	$(CXX) $(CXXFLAGS) $(TORCH) main.cpp -o $@ $(LDLIBS)

.PHONY: run

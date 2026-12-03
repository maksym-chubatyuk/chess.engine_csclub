LIBTORCH ?= $(abspath libtorch)
CXXFLAGS = -O3 -march=native -std=c++20 -isystem $(LIBTORCH)/include -isystem $(LIBTORCH)/include/torch/csrc/api/include
LDLIBS = -L$(LIBTORCH)/lib -Wl,-rpath,$(LIBTORCH)/lib -Wl,--no-as-needed -ltorch_cuda -Wl,--as-needed -ltorch -ltorch_cpu -lc10

run: trainer
	./trainer

trainer: main.cpp chess.h model.h
	$(CXX) $(CXXFLAGS) main.cpp -o $@ $(LDLIBS)

.PHONY: run

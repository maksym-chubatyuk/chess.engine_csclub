#!/bin/sh
cd "$(dirname "$0")"
ok=1
for c in nvidia-smi make zstd tar curl "${CXX:-g++}" "${CUDA:-/opt/cuda}/bin/nvcc"; do
    command -v "$c" >/dev/null || { echo "missing: $c"; ok=0; }
done
[ -f "${LIBTORCH:-libtorch}/lib/libtorch_cuda.so" ] || { echo "missing: libtorch, get it with:"; echo "  curl -L https://download.pytorch.org/libtorch/cu134/libtorch-shared-with-deps-2.15.0%2Bcu134.zip -o libtorch.zip && unzip -q libtorch.zip && rm libtorch.zip"; ok=0; }
ldconfig -p | grep -q libcudnn_graph.so.9 || { echo "missing: cudnn"; ok=0; }
[ "$(ls data/*.zst 2>/dev/null | wc -l)" -ge 10 ] || { echo "missing: data (run ./download.sh)"; ok=0; }
[ $ok = 1 ] && echo "all good"

# Makefile: 编译 naive / online softmax 为可执行(自测)和 .so(给 bench.py 调)
NVCC = nvcc
NVCC_FLAGS = -O3 -arch=sm_89 --expt-relaxed-constexpr

# -arch=sm_89 是 Ada(40xx/50xx)。你的卡若是别的架构:
#   nGPU-32GB 若是 Ada -> sm_89;若是 Ampere -> sm_86;不确定就先不指定 -arch 让 nvcc 自适应。
# 跑 `nvidia-smi --query-gpu=compute_cap --format=csv` 看算力版本再定。
# 算力 8.9 -> sm_89, 8.6 -> sm_86, 9.0 -> sm_90

.PHONY: all clean test bench

all: naive_softmax online_softmax naive_softmax.so online_softmax.so

# 可执行(自测正确性)
naive_softmax: naive_softmax.cu
	$(NVCC) $(NVCC_FLAGS) naive_softmax.cu -o naive_softmax
online_softmax: online_softmax.cu
	$(NVCC) $(NVCC_FLAGS) online_softmax.cu -o online_softmax

# 动态库(给 bench.py 通过 ctypes 调用)
naive_softmax.so: naive_softmax.cu
	$(NVCC) $(NVCC_FLAGS) -Xcompiler -fPIC -shared naive_softmax.cu -o naive_softmax.so
online_softmax.so: online_softmax.cu
	$(NVCC) $(NVCC_FLAGS) -Xcompiler -fPIC -shared online_softmax.cu -o online_softmax.so

test: all
	./naive_softmax
	./online_softmax

bench: all
	python bench.py

clean:
	rm -f naive_softmax online_softmax naive_softmax.so online_softmax.so

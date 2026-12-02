ifeq ($(origin CXX), default)
CXX      := $(shell test -x /opt/rh/gcc-toolset-14/root/bin/g++ && echo /opt/rh/gcc-toolset-14/root/bin/g++ || echo g++)
endif
NVCC     ?= /usr/local/cuda/bin/nvcc
ZSTD_FLG := $(shell test -f /usr/include/zstd.h && echo "-DHAVE_ZSTD")
ZSTD_LIB := $(shell test -f /usr/include/zstd.h && echo "-lzstd")
CXXFLAGS := -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Wno-unused-parameter -Iinclude $(ZSTD_FLG)
CUDA_INC ?= /usr/local/cuda/include
CUDA_LIB ?= /usr/local/cuda/lib64
NVCCFLAGS:= -O3 -arch=sm_86 -std=c++17 -Xcompiler "-fopenmp -O3 -march=native" -DUSE_CUDA -Iinclude $(ZSTD_FLG)

.PHONY: all cpu cuda clean

all: cpu

cpu: bin/neo_wga bin/neo_align bin/compare_maf_orthology bin/eval_s1_columns bin/eval_real_biology_maf bin/gen_and_eval_scaling

bin/neo_wga: src/neo_wga_main.cpp include/*.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/neo_wga_main.cpp -o bin/neo_wga -lstdc++fs $(ZSTD_LIB)
	@ln -sf neo_wga bin/avian_wga

bin/neo_align: src/neo_align_main.cpp include/*.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/neo_align_main.cpp -o bin/neo_align -lstdc++fs
	@ln -sf neo_align bin/avian_align

bin/compare_maf_orthology: src/compare_maf_orthology.cpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/compare_maf_orthology.cpp -o bin/compare_maf_orthology

bin/eval_s1_columns: src/eval_s1_columns.cpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/eval_s1_columns.cpp -o bin/eval_s1_columns

bin/eval_real_biology_maf: src/eval_real_biology_maf.cpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/eval_real_biology_maf.cpp -o bin/eval_real_biology_maf

bin/gen_and_eval_scaling: src/gen_and_eval_scaling.cpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/gen_and_eval_scaling.cpp -o bin/gen_and_eval_scaling -lstdc++fs

cuda: build/cuda_align_kernels.o src/neo_wga_main.cpp src/neo_align_main.cpp src/compare_maf_orthology.cpp src/eval_s1_columns.cpp src/eval_real_biology_maf.cpp src/gen_and_eval_scaling.cpp include/*.hpp
	@mkdir -p bin build
	$(CXX) $(CXXFLAGS) -DUSE_CUDA -I$(CUDA_INC) src/neo_wga_main.cpp build/cuda_align_kernels.o -L$(CUDA_LIB) -lcudart -lstdc++fs $(ZSTD_LIB) -o bin/neo_wga
	$(CXX) $(CXXFLAGS) -DUSE_CUDA -I$(CUDA_INC) src/neo_align_main.cpp build/cuda_align_kernels.o -L$(CUDA_LIB) -lcudart -lstdc++fs $(ZSTD_LIB) -o bin/neo_align
	@ln -sf neo_wga bin/avian_wga
	@ln -sf neo_align bin/avian_align
	$(CXX) $(CXXFLAGS) src/compare_maf_orthology.cpp -o bin/compare_maf_orthology
	$(CXX) $(CXXFLAGS) src/eval_s1_columns.cpp -o bin/eval_s1_columns
	$(CXX) $(CXXFLAGS) src/eval_real_biology_maf.cpp -o bin/eval_real_biology_maf
	$(CXX) $(CXXFLAGS) src/gen_and_eval_scaling.cpp -o bin/gen_and_eval_scaling -lstdc++fs

build/cuda_align_kernels.o: src/cuda_align_kernels.cu include/*.hpp
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -c src/cuda_align_kernels.cu -o build/cuda_align_kernels.o

clean:
	rm -rf build/*.o bin/neo_wga bin/neo_align bin/avian_wga bin/avian_align bin/compare_maf_orthology bin/eval_s1_columns bin/eval_real_biology_maf bin/gen_and_eval_scaling

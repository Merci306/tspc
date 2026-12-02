# ExpertPlex APK Demo — Makefile
# Pass SM=120 (5090) or SM=110 (Thor) on command line: make SM=120

NVCC ?= /usr/local/cuda/bin/nvcc
NVCC_FLAGS := -O3 -std=c++17 --extended-lambda -lineinfo

SM ?= 120

ifeq ($(SM),110)
  ARCH_FLAGS := -arch=sm_110
else ifeq ($(SM),120)
  ARCH_FLAGS := -arch=sm_120a
else
  ARCH_FLAGS := -arch=sm_$(SM)
endif

TARGETS := preempt_signal sm_allocator moe_simulator benchmark

.PHONY: all clean

all: $(TARGETS)

preempt_signal: preempt_signal.cu common.cuh
	$(NVCC) $(NVCC_FLAGS) $(ARCH_FLAGS) -o $@ $<

sm_allocator: sm_allocator.cu common.cuh
	$(NVCC) $(NVCC_FLAGS) $(ARCH_FLAGS) -o $@ $<

moe_simulator: moe_simulator.cu common.cuh
	$(NVCC) $(NVCC_FLAGS) $(ARCH_FLAGS) -o $@ $<

benchmark: benchmark.cu persistent_kernel.cu common.cuh
	$(NVCC) $(NVCC_FLAGS) $(ARCH_FLAGS) -o $@ benchmark.cu -lpthread

clean:
	rm -f $(TARGETS)

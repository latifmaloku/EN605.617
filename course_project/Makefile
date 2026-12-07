CXX ?= g++
NVCC ?= nvcc

STD := -std=c++17
OPENCV_CFLAGS := $(shell pkg-config --cflags opencv4 2>/dev/null)
OPENCV_LIBS := $(shell pkg-config --libs opencv4 2>/dev/null)

CXXFLAGS := $(STD) $(OPENCV_CFLAGS) -O2
NVCCFLAGS := $(STD) $(OPENCV_CFLAGS) -O2

CPU_OBJECTS := main_cpu.o contour_selector.o snake_CPU.o
GPU_OBJECTS := main_gpu.o contour_selector.o snake_CPU.o snake_GPU.o

.PHONY: all cpu gpu clean help

all: cpu

cpu: snake_app

gpu: snake_app_gpu

snake_app: $(CPU_OBJECTS)
	$(CXX) $(STD) $^ -o $@ $(OPENCV_LIBS)

snake_app_gpu: $(GPU_OBJECTS)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(OPENCV_LIBS) -lcudart -lcufft

main_cpu.o: main.cpp snake_base.hpp snake_constants.hpp snake_options.hpp snake_CPU.hpp contour_selector.hpp
	$(CXX) $(CXXFLAGS) -DNO_GPU -c $< -o $@

main_gpu.o: main.cpp snake_base.hpp snake_constants.hpp snake_options.hpp snake_CPU.hpp snake_GPU.hpp contour_selector.hpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

contour_selector.o: contour_selector.cpp contour_selector.hpp snake_options.hpp snake_constants.hpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

snake_CPU.o: snake_CPU.cpp snake_CPU.hpp snake_base.hpp snake_constants.hpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

snake_GPU.o: snake_GPU.cu snake_GPU.hpp snake_base.hpp snake_constants.hpp fft_sharpening.cuh
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

clean:
	rm -f *.o snake_app snake_app_gpu

help:
	@echo "Targets:"
	@echo "  make cpu        Build the CPU executable (snake_app)"
	@echo "  make gpu        Build the CPU and CUDA executable (snake_app_gpu)"
	@echo "  make clean      Remove build outputs"

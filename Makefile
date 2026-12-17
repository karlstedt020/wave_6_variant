ARCH = sm_60
HOST_COMP = mpicc
CUDA_HOST_CC = gcc
NVCC = nvcc
CXX = $(MPICXX)
MPICXX = mpicxx

CXXFLAGS = -O3 -std=c++11
NVFLAGS = -O3 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP) -Xcompiler -O3 -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX

all: cpu wave_cuda

cpu: wave_seq wave_omp wave_mpi wave_hyb

wave_seq: seq/wave_seq.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

wave_omp: openmp/wave_omp.cpp
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $<

wave_mpi: mpi/wave_mpi.cpp
	$(MPICXX) $(CXXFLAGS) -o $@ $<

wave_hyb: mpi/wave_mpi.cpp
	$(MPICXX) $(CXXFLAGS) -fopenmp -o $@ $<

wave_cuda: cuda/wave_cuda.cu
	OMPI_CC=$(CUDA_HOST_CC) $(NVCC) $(NVFLAGS) -o $@ $< -lstdc++ -lm

clean:
	rm -f wave_seq wave_omp wave_mpi wave_hyb wave_cuda

.PHONY: all cpu clean

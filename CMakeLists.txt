cmake_minimum_required(VERSION 3.20)
project(parallel_attention LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(ATTN_GPU "Build the CUDA/cuBLAS path (kernels_gpu.cu) instead of the CPU/BLAS path" OFF)
option(ATTN_NCCL "GPU path: communicate through NCCL (default) instead of GPU-aware MPI" ON)
set(ATTN_MPIEXEC_EXTRA "--oversubscribe" CACHE STRING "Extra mpiexec flags for tests")
set(ATTN_TEST_RANKS 1 2 4 8 CACHE STRING "Rank counts used by ctest")

find_package(MPI REQUIRED COMPONENTS CXX)

if(ATTN_GPU)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 90)  # GH200
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(KERNEL_SOURCES src/kernels_gpu.cu)
  set(BLAS_LIBS CUDA::cudart CUDA::cublas)
  set(BLAS_NAME cuBLAS)
  if(ATTN_NCCL)
    find_path(NCCL_INCLUDE_DIR nccl.h HINTS ENV NCCL_HOME ${CUDAToolkit_INCLUDE_DIRS} PATH_SUFFIXES include REQUIRED)
    find_library(NCCL_LIBRARY nccl HINTS ENV NCCL_HOME ${CUDAToolkit_LIBRARY_DIR} PATH_SUFFIXES lib lib64 REQUIRED)
  endif()
elseif(APPLE)
  find_library(ACCELERATE Accelerate REQUIRED)
  set(KERNEL_SOURCES src/kernels_cpu.cpp)
  set(BLAS_LIBS ${ACCELERATE})
  set(BLAS_DEFS ATTN_ACCELERATE ACCELERATE_NEW_LAPACK)
  set(BLAS_NAME Accelerate)
else()
  set(BLA_VENDOR OpenBLAS)
  find_package(BLAS REQUIRED)
  set(KERNEL_SOURCES src/kernels_cpu.cpp)
  set(BLAS_LIBS ${BLAS_LIBRARIES})
  set(BLAS_NAME OpenBLAS)
  # FindBLAS gives no include directory; look for cblas.h next to the library (e.g. <prefix>/lib64 -> <prefix>/include).
  list(GET BLAS_LIBRARIES 0 BLAS_FIRST_LIB)
  get_filename_component(BLAS_LIB_DIR "${BLAS_FIRST_LIB}" DIRECTORY)
  find_path(CBLAS_INCLUDE_DIR cblas.h HINTS "${BLAS_LIB_DIR}/../include" PATH_SUFFIXES openblas REQUIRED)
endif()

# Local kernels and device memory (one backend, no MPI), then the distributed-attention library on top.
add_library(attn_kernels ${KERNEL_SOURCES})
target_include_directories(attn_kernels PUBLIC include)
if(CBLAS_INCLUDE_DIR)
  target_include_directories(attn_kernels PRIVATE ${CBLAS_INCLUDE_DIR})
endif()
target_link_libraries(attn_kernels PUBLIC ${BLAS_LIBS})
target_compile_definitions(attn_kernels PRIVATE ${BLAS_DEFS} ATTN_BLAS_NAME="${BLAS_NAME}")
target_compile_options(attn_kernels PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)

# Library: distributed attention (include/attn, src).
add_library(attn
  src/attention.cpp
  src/registry.cpp
  src/costmodel.cpp
  src/comm.cpp
  $<IF:$<AND:$<BOOL:${ATTN_GPU}>,$<BOOL:${ATTN_NCCL}>>,src/comm_nccl.cpp,src/comm_mpi.cpp>
  src/grid.cpp
  src/layout.cpp
  src/timers.cpp
  src/algs/attn3d.cpp
  src/algs/split.cpp
  src/algs/ring.cpp
  src/algs/softmax_v.cpp)
target_include_directories(attn PUBLIC include PRIVATE src)
target_link_libraries(attn PUBLIC attn_kernels MPI::MPI_CXX)
target_compile_options(attn PRIVATE -Wall -Wextra)
if(ATTN_GPU AND ATTN_NCCL)
  target_include_directories(attn PRIVATE ${NCCL_INCLUDE_DIR})
  target_link_libraries(attn PRIVATE ${NCCL_LIBRARY} CUDA::cudart)
endif()

# Benchmark harness for the paper: generated inputs, fp64 reference, measurement protocol, CSV output.
add_library(attn_bench
  bench/inputs.cpp
  bench/reference.cpp
  bench/stats.cpp
  bench/harness.cpp
  bench/report.cpp)
target_include_directories(attn_bench PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(attn_bench PUBLIC attn)
target_compile_options(attn_bench PRIVATE -Wall -Wextra)

add_executable(attnbench bench/main.cpp)
target_link_libraries(attnbench PRIVATE attn_bench)

enable_testing()
add_executable(test_costmodel tests/test_costmodel.cpp)
target_link_libraries(test_costmodel PRIVATE attn_bench)
add_test(NAME test_costmodel COMMAND test_costmodel)
add_executable(test_kernels tests/test_kernels.cpp)
target_link_libraries(test_kernels PRIVATE attn_kernels)
add_test(NAME test_kernels COMMAND test_kernels)

find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(NAME test_tools COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_tools.py)
endif()

foreach(test test_correctness test_words test_timers)
  add_executable(${test} tests/${test}.cpp)
  target_link_libraries(${test} PRIVATE attn_bench)
  foreach(np ${ATTN_TEST_RANKS})
    add_test(NAME ${test}_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${ATTN_MPIEXEC_EXTRA} $<TARGET_FILE:${test}>)
    # Small problems, several ranks per core set: threaded BLAS would only oversubscribe the cores.
    set_tests_properties(${test}_np${np} PROPERTIES
                         ENVIRONMENT "OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1;VECLIB_MAXIMUM_THREADS=1")
  endforeach()
endforeach()
# Inter-node word counters, with every 2 ranks pretending to be a node (one machine is enough).
foreach(np ${ATTN_TEST_RANKS})
  if(np GREATER 2)
    add_test(NAME test_words_np${np}_2pernode
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${ATTN_MPIEXEC_EXTRA} $<TARGET_FILE:test_words>)
    set_tests_properties(test_words_np${np}_2pernode PROPERTIES
                         ENVIRONMENT "ATTN_RANKS_PER_NODE=2;OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1;VECLIB_MAXIMUM_THREADS=1")
  endif()
endforeach()

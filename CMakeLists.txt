cmake_minimum_required(VERSION 3.20)
project(adp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -Wno-deprecated-declarations)

# ---- OpenMP via Homebrew libomp (Apple clang) ----
set(LIBOMP_ROOT /opt/homebrew/opt/libomp)
if(NOT EXISTS ${LIBOMP_ROOT}/include/omp.h)
    message(FATAL_ERROR "libomp not found at ${LIBOMP_ROOT}. Run: brew install libomp")
endif()

add_library(adp_openmp_flags INTERFACE)
target_compile_options(adp_openmp_flags INTERFACE -Xpreprocessor -fopenmp)
target_include_directories(adp_openmp_flags INTERFACE ${LIBOMP_ROOT}/include)
target_link_libraries(adp_openmp_flags INTERFACE ${LIBOMP_ROOT}/lib/libomp.dylib)

# ---- OpenCL framework (ships with macOS) ----
find_library(OPENCL_FRAMEWORK OpenCL REQUIRED)
add_library(adp_opencl_flags INTERFACE)
target_link_libraries(adp_opencl_flags INTERFACE ${OPENCL_FRAMEWORK})
target_compile_definitions(adp_opencl_flags INTERFACE
    CL_SILENCE_DEPRECATION
    CL_TARGET_OPENCL_VERSION=120
    ADP_KERNEL_DIR="${CMAKE_SOURCE_DIR}/kernels"
)

# ---- Core library ----
add_library(adp
    src/backends/serial/vector_add.cpp
    src/backends/openmp/vector_add.cpp
    src/backends/opencl/vector_add.cpp
    src/backends/opencl/context.cpp
)
target_include_directories(adp PUBLIC include)
target_include_directories(adp PRIVATE src)
target_link_libraries(adp PUBLIC adp_openmp_flags adp_opencl_flags)

# ---- Tests / Demo ----
add_executable(hello_backends tests/hello_backends.cpp)
target_link_libraries(hello_backends PRIVATE adp)

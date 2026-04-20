adp/
├── CMakeLists.txt          ← build system, finds libomp + OpenCL framework
├── include/adp/adp.hpp     ← public API header (Backend enum + vector_add decls)
├── src/backends/
│   ├── serial/vector_add.cpp    ← plain C++ loop
│   ├── openmp/vector_add.cpp    ← #pragma omp parallel for
│   └── opencl/
│       ├── context.{hpp,cpp}    ← reusable GPU context + kernel loader
│       └── vector_add.cpp       ← host code that dispatches to GPU
├── kernels/vector_add.cl   ← OpenCL kernel source
└── tests/hello_backends.cpp ← runs all 3, verifies results match

#pragma once
#include <cstddef>
#include <cstdint>

namespace adp {

enum class Backend { Serial, OpenMP, OpenCL };
const char* backend_name(Backend b);

namespace backends {

// Day-1 hello-world surface. Each backend exposes the same vector_add.
// c[i] = a[i] + b[i], for i in [0, n)
namespace serial  { void vector_add(const float* a, const float* b, float* c, std::size_t n); }
namespace openmp  { void vector_add(const float* a, const float* b, float* c, std::size_t n); }
namespace opencl  { void vector_add(const float* a, const float* b, float* c, std::size_t n); }

} // namespace backends
} // namespace adp

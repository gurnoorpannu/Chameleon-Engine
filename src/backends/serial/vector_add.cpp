#include "adp/adp.hpp"

namespace adp::backends::serial {

void vector_add(const float* a, const float* b, float* c, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) c[i] = a[i] + b[i];
}

} // namespace adp::backends::serial

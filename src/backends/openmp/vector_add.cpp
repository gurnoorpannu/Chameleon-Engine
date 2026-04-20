#include "adp/adp.hpp"
#include <omp.h>

namespace adp::backends::openmp {

void vector_add(const float* a, const float* b, float* c, std::size_t n) {
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < static_cast<long long>(n); ++i) {
        c[i] = a[i] + b[i];
    }
}

} // namespace adp::backends::openmp

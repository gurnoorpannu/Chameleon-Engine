#include "adp/adp.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace adp {
const char* backend_name(Backend b) {
    switch (b) {
        case Backend::Serial: return "serial";
        case Backend::OpenMP: return "openmp";
        case Backend::OpenCL: return "opencl";
    }
    return "?";
}
}

static bool verify(const std::vector<float>& c,
                   const std::vector<float>& a,
                   const std::vector<float>& b) {
    for (size_t i = 0; i < c.size(); ++i) {
        float expected = a[i] + b[i];
        if (std::fabs(c[i] - expected) > 1e-5f) {
            std::fprintf(stderr, "  mismatch at %zu: got %f expected %f\n", i, c[i], expected);
            return false;
        }
    }
    return true;
}

int main() {
    const size_t N = 1 << 20;  // 1M elements
    std::vector<float> a(N), b(N), c(N);
    for (size_t i = 0; i < N; ++i) {
        a[i] = static_cast<float>(i) * 0.001f;
        b[i] = static_cast<float>(i) * 0.002f;
    }

    auto run = [&](adp::Backend tag, auto fn) {
        std::fill(c.begin(), c.end(), 0.0f);
        fn(a.data(), b.data(), c.data(), N);
        bool ok = verify(c, a, b);
        std::printf("  [%s] %s\n", adp::backend_name(tag), ok ? "OK" : "FAIL");
        return ok;
    };

    std::printf("hello_backends: N=%zu\n", N);
    bool ok = true;
    ok &= run(adp::Backend::Serial, adp::backends::serial::vector_add);
    ok &= run(adp::Backend::OpenMP, adp::backends::openmp::vector_add);
    ok &= run(adp::Backend::OpenCL, adp::backends::opencl::vector_add);
    std::printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
    return ok ? 0 : 1;
}

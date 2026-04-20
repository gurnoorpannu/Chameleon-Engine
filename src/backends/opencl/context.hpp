#pragma once
#include <OpenCL/opencl.h>
#include <string>

namespace adp::backends::opencl {

// Lazily-initialized process-wide OpenCL context. First call discovers a GPU
// device, creates context + in-order command queue. Later calls reuse them.
struct Context {
    cl_platform_id   platform = nullptr;
    cl_device_id     device   = nullptr;
    cl_context       ctx      = nullptr;
    cl_command_queue queue    = nullptr;
};

const Context& get_context();

// Build a program from a .cl file in ADP_KERNEL_DIR and return the named kernel.
// Caller owns the returned cl_kernel (clReleaseKernel) and cl_program (clReleaseProgram).
cl_kernel build_kernel(const std::string& file_name,
                       const std::string& kernel_name,
                       cl_program* out_program);

void check(cl_int err, const char* where);

} // namespace adp::backends::opencl

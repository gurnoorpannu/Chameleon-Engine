#include "adp/adp.hpp"
#include "context.hpp"

namespace adp::backends::opencl {

void vector_add(const float* a, const float* b, float* c, std::size_t n) {
    const Context& ctx = get_context();
    cl_int err;

    cl_program program = nullptr;
    cl_kernel kernel = build_kernel("vector_add.cl", "vector_add", &program);

    size_t bytes = n * sizeof(float);
    cl_mem dA = clCreateBuffer(ctx.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               bytes, const_cast<float*>(a), &err); check(err, "clCreateBuffer A");
    cl_mem dB = clCreateBuffer(ctx.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               bytes, const_cast<float*>(b), &err); check(err, "clCreateBuffer B");
    cl_mem dC = clCreateBuffer(ctx.ctx, CL_MEM_WRITE_ONLY, bytes, nullptr, &err);
    check(err, "clCreateBuffer C");

    cl_uint n32 = static_cast<cl_uint>(n);
    check(clSetKernelArg(kernel, 0, sizeof(cl_mem),  &dA),  "arg0");
    check(clSetKernelArg(kernel, 1, sizeof(cl_mem),  &dB),  "arg1");
    check(clSetKernelArg(kernel, 2, sizeof(cl_mem),  &dC),  "arg2");
    check(clSetKernelArg(kernel, 3, sizeof(cl_uint), &n32), "arg3");

    size_t global = ((n + 63) / 64) * 64;  // round up to multiple of 64
    size_t local  = 64;
    check(clEnqueueNDRangeKernel(ctx.queue, kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr),
          "clEnqueueNDRangeKernel");
    check(clEnqueueReadBuffer(ctx.queue, dC, CL_TRUE, 0, bytes, c, 0, nullptr, nullptr),
          "clEnqueueReadBuffer");
    check(clFinish(ctx.queue), "clFinish");

    clReleaseMemObject(dA);
    clReleaseMemObject(dB);
    clReleaseMemObject(dC);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
}

} // namespace adp::backends::opencl

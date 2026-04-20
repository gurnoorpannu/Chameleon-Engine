#include "context.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace adp::backends::opencl {

void check(cl_int err, const char* where) {
    if (err == CL_SUCCESS) return;
    std::ostringstream oss;
    oss << "OpenCL error " << err << " at " << where;
    throw std::runtime_error(oss.str());
}

static Context make_context() {
    Context c{};
    cl_int err;

    cl_uint n_platforms = 0;
    check(clGetPlatformIDs(0, nullptr, &n_platforms), "clGetPlatformIDs(count)");
    if (n_platforms == 0) throw std::runtime_error("No OpenCL platforms");
    std::vector<cl_platform_id> platforms(n_platforms);
    check(clGetPlatformIDs(n_platforms, platforms.data(), nullptr), "clGetPlatformIDs");

    // Prefer a GPU device; fall back to any device.
    for (auto p : platforms) {
        cl_uint n_dev = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &n_dev) == CL_SUCCESS && n_dev > 0) {
            std::vector<cl_device_id> devs(n_dev);
            check(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, n_dev, devs.data(), nullptr),
                  "clGetDeviceIDs(GPU)");
            c.platform = p;
            c.device = devs[0];
            break;
        }
    }
    if (!c.device) {
        for (auto p : platforms) {
            cl_uint n_dev = 0;
            if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &n_dev) == CL_SUCCESS && n_dev > 0) {
                std::vector<cl_device_id> devs(n_dev);
                check(clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, n_dev, devs.data(), nullptr),
                      "clGetDeviceIDs(ALL)");
                c.platform = p;
                c.device = devs[0];
                break;
            }
        }
    }
    if (!c.device) throw std::runtime_error("No OpenCL GPU/CPU device found");

    c.ctx = clCreateContext(nullptr, 1, &c.device, nullptr, nullptr, &err);
    check(err, "clCreateContext");
    c.queue = clCreateCommandQueue(c.ctx, c.device, 0, &err);
    check(err, "clCreateCommandQueue");
    return c;
}

const Context& get_context() {
    static Context c = make_context();
    return c;
}

static std::string slurp(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Could not open kernel file: " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

cl_kernel build_kernel(const std::string& file_name,
                       const std::string& kernel_name,
                       cl_program* out_program) {
    const Context& c = get_context();
    std::string src = slurp(std::string(ADP_KERNEL_DIR) + "/" + file_name);
    const char* src_ptr = src.c_str();
    size_t src_len = src.size();

    cl_int err;
    cl_program program = clCreateProgramWithSource(c.ctx, 1, &src_ptr, &src_len, &err);
    check(err, "clCreateProgramWithSource");

    err = clBuildProgram(program, 1, &c.device, "", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_size = 0;
        clGetProgramBuildInfo(program, c.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
        std::string log(log_size, '\0');
        clGetProgramBuildInfo(program, c.device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
        clReleaseProgram(program);
        throw std::runtime_error("clBuildProgram failed for " + file_name + ":\n" + log);
    }

    cl_kernel k = clCreateKernel(program, kernel_name.c_str(), &err);
    check(err, "clCreateKernel");
    *out_program = program;
    return k;
}

} // namespace adp::backends::opencl

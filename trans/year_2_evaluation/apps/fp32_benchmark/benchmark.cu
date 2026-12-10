// No model/data dependencies. All measured arithmetic is native FP32.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

#define CUDA_OK(call) do { auto s = (call); if (s != cudaSuccess) \
    throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(s)); } while (0)

constexpr int ACCUMULATORS = 16;
constexpr int UNROLL = 16;
constexpr int ITERATIONS = 4096;
constexpr int THREADS = 256;
constexpr int LAUNCHES_PER_SAMPLE = 5;

// Volatile PTX keeps every counted operation in the compiled kernel. Independent
// accumulators hide FFMA dependency latency. Runtime operands prevent folding.
__global__ void fp32_fma(float* output, int iterations, float multiplier, float addend, float seed) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float value[ACCUMULATORS];
    #pragma unroll
    for (int j = 0; j < ACCUMULATORS; ++j)
        value[j] = float(j + 1 + tid % 17) * seed;
    for (int i = 0; i < iterations; ++i) {
        #pragma unroll
        for (int k = 0; k < UNROLL; ++k) {
            #pragma unroll
            for (int j = 0; j < ACCUMULATORS; ++j)
                asm volatile("fma.rn.f32 %0, %0, %1, %2;"
                             : "+f"(value[j]) : "f"(multiplier), "f"(addend));
        }
    }
    #pragma unroll
    for (int j = 0; j < ACCUMULATORS; ++j)
        output[tid * ACCUMULATORS + j] = value[j];
}

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}

template<class Function>
float timed(Function launch, cudaEvent_t start, cudaEvent_t stop) {
    CUDA_OK(cudaEventRecord(start));
    for (int i = 0; i < LAUNCHES_PER_SAMPLE; ++i) launch();
    CUDA_OK(cudaEventRecord(stop));
    CUDA_OK(cudaEventSynchronize(stop));
    CUDA_OK(cudaGetLastError());
    float ms = 0;
    CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
    if (!(ms > 0 && std::isfinite(ms))) throw std::runtime_error("invalid CUDA event time");
    return ms;
}

template<class Function>
void measure(const char* phase, double operations_per_iteration, double seconds, Function launch,
             cudaEvent_t start, cudaEvent_t stop) {
    std::cout << "{\"type\":\"phase\",\"phase\":\"" << phase
              << "\",\"seconds\":" << seconds << "}" << std::endl;
    for (int i = 0; i < 12; ++i) launch(ITERATIONS);
    CUDA_OK(cudaDeviceSynchronize());
    // Time five full-size kernels per sample. The GUI independently
    // refreshes at 10 Hz; it never sets a CUDA deadline or shortens a kernel.
    const double operations_per_launch = operations_per_iteration * ITERATIONS;
    const double operations = operations_per_launch * LAUNCHES_PER_SAMPLE;
    auto begin = Clock::now();
    std::cout << "{\"type\":\"measurement_start\",\"seconds\":" << seconds
              << ",\"kernel_launches_per_sample\":" << LAUNCHES_PER_SAMPLE << "}" << std::endl;
    int index = 0;
    double gpu_seconds = 0;
    while (elapsed(begin) < seconds || index == 0) {
        double window_start = elapsed(begin);
        float gpu_ms = timed([&]() { launch(ITERATIONS); }, start, stop);
        double window_end = elapsed(begin);
        gpu_seconds += gpu_ms / 1000.0;
        std::cout << "{\"type\":\"sample\",\"phase\":\"" << phase
                  << "\",\"index\":" << index++ << ",\"elapsed_s\":" << window_end
                  << ",\"window_start_s\":" << window_start
                  << ",\"window_end_s\":" << window_end
                  << ",\"gpu_ms\":" << gpu_ms << ",\"kernel_launches\":" << LAUNCHES_PER_SAMPLE
                  << ",\"iterations_per_launch\":" << ITERATIONS
                  << ",\"iterations_executed\":" << ITERATIONS * LAUNCHES_PER_SAMPLE
                  << ",\"operations_per_iteration\":" << operations_per_iteration
                  << ",\"operations_per_launch\":" << operations_per_launch
                  << ",\"operations\":" << operations << ",\"repeats\":" << LAUNCHES_PER_SAMPLE
                  << ",\"tflops\":" << operations / (gpu_ms * 1.0e9) << "}"
                  << std::endl;
    }
    std::cout << "{\"type\":\"measurement_end\",\"elapsed_s\":" << elapsed(begin)
              << ",\"gpu_elapsed_s\":" << gpu_seconds << ",\"samples\":" << index << "}" << std::endl;
}

int main(int argc, char** argv) {
    try {
        // The launcher passes only duration; all work is native FP32 FMA.
        double seconds = argc > 1 ? std::stod(argv[1]) : 30.0;
        if (argc > 2 || !(seconds > 0 && seconds <= 600))
            throw std::runtime_error("invalid duration");
        setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
        std::cout << std::setprecision(15);
        cudaDeviceProp prop{};
        CUDA_OK(cudaGetDeviceProperties(&prop, 0));
        if (prop.major != 8 || prop.minor != 7)
            throw std::runtime_error("this build targets Jetson sm_87 only");
        int runtime = 0, driver = 0;
        CUDA_OK(cudaRuntimeGetVersion(&runtime));
        CUDA_OK(cudaDriverGetVersion(&driver));
        std::cout << "{\"type\":\"device\",\"name\":\"" << prop.name
                  << "\",\"sm_count\":" << prop.multiProcessorCount
                  << ",\"compute_capability\":\"8.7\",\"cuda_cores_per_sm\":128"
                  << ",\"cuda_cores\":" << prop.multiProcessorCount * 128
                  << ",\"cuda_runtime\":" << runtime << ",\"cuda_driver\":" << driver
                  << ",\"warmup_launches\":12"
                  << ",\"tf32_enabled\":false,\"fp16_enabled\":false"
                  << ",\"instruction\":\"fma.rn.f32\"}"
                  << std::endl;
        cudaEvent_t start, stop;
        CUDA_OK(cudaEventCreate(&start)); CUDA_OK(cudaEventCreate(&stop));
            int blocks = prop.multiProcessorCount * 8;
            int count = blocks * THREADS;
            float* output;
            CUDA_OK(cudaMalloc(&output, size_t(count) * ACCUMULATORS * sizeof(float)));
            const float multiplier = 0.99999994f, addend = 0.0000001f, seed = 0.01f;
            int last_iterations = ITERATIONS;
            auto launch = [&](int iterations) {
                last_iterations = iterations;
                fp32_fma<<<blocks, THREADS>>>(output, iterations, multiplier, addend, seed);
            };
            double ops_per_iteration = double(count) * UNROLL * ACCUMULATORS * 2.0;
            measure("fma", ops_per_iteration, seconds, launch, start, stop);
            double max_error = 0;
            for (int tid : {0, 17, count / 2 + 3, count - 1}) {
                float actual[ACCUMULATORS];
                CUDA_OK(cudaMemcpy(actual, output + tid * ACCUMULATORS,
                                   sizeof(actual), cudaMemcpyDeviceToHost));
                for (int j = 0; j < ACCUMULATORS; ++j) {
                    float expected = float(j + 1 + tid % 17) * seed;
                    for (int i = 0; i < last_iterations * UNROLL; ++i)
                        expected = std::fma(expected, multiplier, addend);
                    if (!std::isfinite(actual[j])) throw std::runtime_error("non-finite FP32 FMA output");
                    max_error = std::max(max_error, double(std::abs(actual[j] - expected)));
                }
            }
            if (!std::isfinite(max_error) || max_error > 1e-6)
                throw std::runtime_error("FP32 FMA numerical validation failed");
            std::cout << "{\"type\":\"validation\",\"phase\":\"fma\",\"passed\":true,"
                      << "\"checked_values\":64,\"last_kernel_iterations\":" << last_iterations
                      << ",\"max_abs_error\":" << max_error << "}"
                      << std::endl;
            CUDA_OK(cudaFree(output));
        CUDA_OK(cudaEventDestroy(start)); CUDA_OK(cudaEventDestroy(stop));
        std::cout << "{\"type\":\"complete\"}" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}

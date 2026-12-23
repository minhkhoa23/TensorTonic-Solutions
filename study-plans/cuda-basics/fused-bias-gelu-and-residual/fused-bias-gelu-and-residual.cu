#include <cuda_runtime.h>

__global__ void kernel(const float* X, const float* bias, const float* residual, float* output,
                       int M, int N) {
    // Compute one output per valid matrix position.
    // Step 1: Global thread index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Step 2: Boundary check
    if (idx >= M * N) return;

    // Step 3: Get column index
    int col = idx % N;

    // Step 4: Add bias
    float z = X[idx] + bias[col];

    // Step 5: GELU activation
    float gelu = 0.5f * z *
        (1.0f + erff(z / sqrtf(2.0f)));

    // Step 6: Add residual
    output[idx] = gelu + residual[idx];
}

extern "C" void solve(const float* X, const float* bias, const float* residual, float* output,
                      int M, int N) {
    kernel<<<(M * N + 255) / 256, 256>>>(X, bias, residual, output, M, N);
    cudaDeviceSynchronize();
}
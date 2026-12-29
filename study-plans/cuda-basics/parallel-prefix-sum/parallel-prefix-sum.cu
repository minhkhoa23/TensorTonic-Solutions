#include <cuda_runtime.h>

__global__ void prefix_sum(const int* input, int* output, int N) {
    // Compute the inclusive prefix sums.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    int sum = 0;

    for (int i = 0; i <= idx; i++) {
        sum += input[i];
    }

    output[idx] = sum;
}

extern "C" void solve(const int* input, int* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    prefix_sum<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}
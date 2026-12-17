#include <cuda_runtime.h>

__global__ void kernel(const int* values, int* output, int N, int bins) {
    // Count the occurrences of each bin index.
    // Step 1: Calculate global thread index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Step 2: Boundary check
    if (idx >= N) return;

    // Step 3: Get bin index
    int bin = values[idx];

    // Step 4: Check valid bin and increment
    if (bin >= 0 && bin < bins) {
        atomicAdd(&output[bin], 1);
    }

}

extern "C" void solve(const int* values, int* output, int N, int bins) {
    cudaMemset(output, 0, bins * sizeof(int));
    kernel<<<(N + 255) / 256, 256>>>(values, output, N, bins);
    cudaDeviceSynchronize();
}
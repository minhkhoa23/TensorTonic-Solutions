#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

__global__ void cross_entropy_row_kernel(const float* logits, const int* target, float* partial, int B, int C) {
    // Write code here
    __shared__ float s_data[256];

    int tid = threadIdx.x;
    int row = blockIdx.x;

    if (row >= B) return;

    // Step 1: Find local maximum
    float local_max = -FLT_MAX;

    for (int j = tid; j < C; j += blockDim.x) {
        local_max = fmaxf(
            local_max,
            logits[row * C + j]
        );
    }

    s_data[tid] = local_max;
    __syncthreads();

    // Step 2: Max reduction
    for (int stride = blockDim.x / 2;
         stride > 0;
         stride /= 2) {

        if (tid < stride) {
            s_data[tid] = fmaxf(
                s_data[tid],
                s_data[tid + stride]
            );
        }

        __syncthreads();
    }

    float max_val = s_data[0];

    // Ensure all threads have read max_val
    __syncthreads();

    // Step 3: Calculate local exponential sum
    float local_sum = 0.0f;

    for (int j = tid; j < C; j += blockDim.x) {
        local_sum += expf(
            logits[row * C + j] - max_val
        );
    }

    s_data[tid] = local_sum;
    __syncthreads();

    // Step 4: Sum reduction
    for (int stride = blockDim.x / 2;
         stride > 0;
         stride /= 2) {

        if (tid < stride) {
            s_data[tid] += s_data[tid + stride];
        }

        __syncthreads();
    }

    // Step 5: Calculate cross-entropy loss
    if (tid == 0) {
        int t = target[row];

        float target_logit = logits[row * C + t];

        float row_loss = logf(s_data[0])
                       + (max_val - target_logit);

        atomicAdd(partial, row_loss);
    }
}

__global__ void cross_entropy_finalize_kernel(float* loss, int B) {
    // Write code here
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        loss[0] /= B;
    }
}

extern "C" void solve(const float* logits, const int* target, float* loss, int B, int C) {
    cudaMemset(loss, 0, sizeof(float));

    int threads = 256;
    dim3 blocks(B);
    cross_entropy_row_kernel<<<blocks, threads>>>(logits, target, loss, B, C);
    cross_entropy_finalize_kernel<<<1, 1>>>(loss, B);
    cudaDeviceSynchronize();
}
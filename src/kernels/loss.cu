extern "C" __global__ void softmax_xent_backward(
    const float *logits,
    const int *targets,
    float *dlogits,
    float *loss_out,
    int batch,
    int vocab
) {
    int sample = blockIdx.x;
    int tid = threadIdx.x;
    if (sample >= batch) return;

    __shared__ float max_buf[256];
    __shared__ float sum_buf[256];
    __shared__ float row_max;
    __shared__ float row_sum;

    const float *row = logits + sample * vocab;
    float *drow = dlogits + sample * vocab;
    int target = targets[sample];

    float local_max = -3.402823466e+38F;
    for (int j = tid; j < vocab; j += blockDim.x) {
        float v = row[j];
        if (v > local_max) local_max = v;
    }
    max_buf[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && max_buf[tid + stride] > max_buf[tid])
            max_buf[tid] = max_buf[tid + stride];
        __syncthreads();
    }
    row_max = max_buf[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int j = tid; j < vocab; j += blockDim.x)
        local_sum += expf(row[j] - row_max);
    sum_buf[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sum_buf[tid] += sum_buf[tid + stride];
        __syncthreads();
    }
    row_sum = sum_buf[0];
    __syncthreads();

    if (tid == 0) {
        float p = expf(row[target] - row_max) / row_sum;
        atomicAdd(loss_out, -logf(fmaxf(p, 1e-9f)) / (float)batch);
    }

    for (int j = tid; j < vocab; j += blockDim.x) {
        float p = expf(row[j] - row_max) / row_sum;
        drow[j] = (p - (j == target ? 1.0f : 0.0f)) / (float)batch;
    }
}

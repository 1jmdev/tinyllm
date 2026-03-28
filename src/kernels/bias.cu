extern "C" __global__ void add_bias_tanh(float *out, const float *bias, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int col = idx % cols;
    float v = out[idx] + bias[col];
    out[idx] = tanhf(v);
}

extern "C" __global__ void add_bias(float *out, const float *bias, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int col = idx % cols;
    out[idx] += bias[col];
}

extern "C" __global__ void residual_bias_tanh(
    float *out,
    const float *residual,
    const float *bias,
    int rows,
    int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int col = idx % cols;
    float v = out[idx] + residual[idx] + bias[col];
    out[idx] = tanhf(v);
}

extern "C" __global__ void tanh_backward(
    const float *grad,
    const float *activated,
    float *out,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float a = activated[idx];
    out[idx] = grad[idx] * (1.0f - a * a);
}

extern "C" __global__ void add_inplace(float *dst, const float *src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] += src[idx];
}

extern "C" __global__ void sum_rows(const float *inp, float *out, int rows, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    float acc = 0.0f;
    for (int row = 0; row < rows; ++row) {
        acc += inp[row * cols + col];
    }
    out[col] = acc;
}

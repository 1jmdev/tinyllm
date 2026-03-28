extern "C" __global__ void adamw_update(
    float *param,
    const float *grad,
    float *m,
    float *v,
    float lr,
    float weight_decay,
    float beta1,
    float beta2,
    float eps,
    float bc1,
    float bc2,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = grad[idx];
    float m_new = beta1 * m[idx] + (1.0f - beta1) * g;
    float v_new = beta2 * v[idx] + (1.0f - beta2) * g * g;
    m[idx] = m_new;
    v[idx] = v_new;
    float m_hat = m_new / bc1;
    float v_hat = v_new / bc2;
    param[idx] -= lr * (m_hat / (sqrtf(v_hat) + eps) + weight_decay * param[idx]);
}

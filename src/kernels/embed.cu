extern "C" __global__ void embedding_forward(
    const float *token_emb,
    const float *pos_emb,
    const int *tokens,
    float *out,
    int batch,
    int seq,
    int emb
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq * emb;
    if (idx >= total) return;
    int d = idx % emb;
    int pos = (idx / emb) % seq;
    int sample = idx / (seq * emb);
    int token = tokens[sample * seq + pos];
    out[idx] = token_emb[token * emb + d] + pos_emb[pos * emb + d];
}

extern "C" __global__ void embedding_backward(
    const float *dx,
    const int *tokens,
    float *d_token,
    float *d_pos,
    int batch,
    int seq,
    int emb
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq * emb;
    if (idx >= total) return;
    int d = idx % emb;
    int pos = (idx / emb) % seq;
    int sample = idx / (seq * emb);
    int token = tokens[sample * seq + pos];
    float g = dx[idx];
    atomicAdd(&d_token[token * emb + d], g);
    atomicAdd(&d_pos[pos * emb + d], g);
}

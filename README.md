# TinyLLM

CUDA-only character language model for Tiny Shakespeare.

What it uses:
- CUDA driver + NVRTC
- cuBLAS for matrix multiplies
- custom CUDA kernels for embeddings, activations, loss, gradients, and AdamW
- no CPU fallback in the training path

Train:

```bash
cargo run --release -- train \
  --device cuda \
  --steps 50000 \
  --batch-size 32 \
  --seq-len 256 \
  --n-embd 128 \
  --hidden 384 \
  --lr 3e-4 \
  --weight-decay 0.1
```

Generate:

```bash
cargo run --release -- generate \
  --checkpoint artifacts/tinyllm.bin \
  --prompt "ROMEO:\n" \
  --tokens 400 \
  --temperature 0.8 \
  --top-k 40
```

Notes:
- `--device` only accepts `cuda`.
- Prompt strings like `"ROMEO:\n"` are unescaped automatically.

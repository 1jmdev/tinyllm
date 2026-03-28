use anyhow::Result;
use cudarc::driver::CudaSlice;

use super::weights::Model;

pub fn run(
    model: &Model,
    batch: usize,
    tokens: &CudaSlice<i32>,
    x: &mut CudaSlice<f32>,
    h1: &mut CudaSlice<f32>,
    h2: &mut CudaSlice<f32>,
    logits: &mut CudaSlice<f32>,
) -> Result<()> {
    let input_dim = model.cfg.seq_len * model.cfg.n_embd;
    model.backend.embedding_forward(
        &model.token_emb,
        &model.pos_emb,
        tokens,
        x,
        batch,
        model.cfg.seq_len,
        model.cfg.n_embd,
    )?;
    model
        .backend
        .linear_forward(x, batch, input_dim, &model.w1, model.cfg.hidden, h1)?;
    model
        .backend
        .add_bias_tanh(h1, &model.b1, batch, model.cfg.hidden)?;
    model
        .backend
        .linear_forward(h1, batch, model.cfg.hidden, &model.w2, model.cfg.hidden, h2)?;
    model
        .backend
        .residual_bias_tanh(h2, h1, &model.b2, batch, model.cfg.hidden)?;
    model.backend.linear_forward(
        h2,
        batch,
        model.cfg.hidden,
        &model.w3,
        model.cfg.vocab,
        logits,
    )?;
    model
        .backend
        .add_bias(logits, &model.b3, batch, model.cfg.vocab)?;
    Ok(())
}

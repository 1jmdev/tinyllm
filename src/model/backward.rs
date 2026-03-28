use anyhow::Result;

use super::weights::Model;
use super::workspace::Workspace;

pub fn run(model: &Model, batch: usize, ws: &mut Workspace) -> Result<()> {
    let input_dim = model.cfg.seq_len * model.cfg.n_embd;

    model.backend.linear_backward_input(
        &ws.dlogits,
        batch,
        model.cfg.vocab,
        &model.w3,
        model.cfg.hidden,
        &mut ws.dh2,
    )?;
    model.backend.linear_backward_weight(
        &ws.h2,
        batch,
        model.cfg.hidden,
        &ws.dlogits,
        model.cfg.vocab,
        &mut ws.dw3,
    )?;
    model
        .backend
        .sum_rows(&ws.dlogits, &mut ws.db3, batch, model.cfg.vocab)?;

    model
        .backend
        .tanh_backward(&ws.dh2, &ws.h2, &mut ws.dh2_pre, batch * model.cfg.hidden)?;
    model.backend.linear_backward_input(
        &ws.dh2_pre,
        batch,
        model.cfg.hidden,
        &model.w2,
        model.cfg.hidden,
        &mut ws.dh1,
    )?;
    model
        .backend
        .add_inplace(&mut ws.dh1, &ws.dh2_pre, batch * model.cfg.hidden)?;
    model.backend.linear_backward_weight(
        &ws.h1,
        batch,
        model.cfg.hidden,
        &ws.dh2_pre,
        model.cfg.hidden,
        &mut ws.dw2,
    )?;
    model
        .backend
        .sum_rows(&ws.dh2_pre, &mut ws.db2, batch, model.cfg.hidden)?;

    model
        .backend
        .tanh_backward(&ws.dh1, &ws.h1, &mut ws.dh1_pre, batch * model.cfg.hidden)?;
    model.backend.linear_backward_input(
        &ws.dh1_pre,
        batch,
        model.cfg.hidden,
        &model.w1,
        input_dim,
        &mut ws.dx,
    )?;
    model.backend.linear_backward_weight(
        &ws.x,
        batch,
        input_dim,
        &ws.dh1_pre,
        model.cfg.hidden,
        &mut ws.dw1,
    )?;
    model
        .backend
        .sum_rows(&ws.dh1_pre, &mut ws.db1, batch, model.cfg.hidden)?;

    model.backend.embedding_backward(
        &ws.dx,
        &ws.tokens,
        &mut ws.d_token_emb,
        &mut ws.d_pos_emb,
        batch,
        model.cfg.seq_len,
        model.cfg.n_embd,
    )?;

    Ok(())
}

pub fn zero_grads(model: &Model, ws: &mut Workspace) -> Result<()> {
    model.backend.zero_f32(&mut ws.loss)?;
    model.backend.zero_f32(&mut ws.d_token_emb)?;
    model.backend.zero_f32(&mut ws.d_pos_emb)?;
    model.backend.zero_f32(&mut ws.dw1)?;
    model.backend.zero_f32(&mut ws.db1)?;
    model.backend.zero_f32(&mut ws.dw2)?;
    model.backend.zero_f32(&mut ws.db2)?;
    model.backend.zero_f32(&mut ws.dw3)?;
    model.backend.zero_f32(&mut ws.db3)?;
    Ok(())
}

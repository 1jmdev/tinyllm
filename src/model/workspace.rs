use anyhow::Result;
use cudarc::driver::CudaSlice;

use super::weights::Model;
use crate::cuda::Backend;

pub struct Workspace {
    pub tokens: CudaSlice<i32>,
    pub targets: CudaSlice<i32>,
    pub x: CudaSlice<f32>,
    pub h1: CudaSlice<f32>,
    pub h2: CudaSlice<f32>,
    pub logits: CudaSlice<f32>,
    pub dlogits: CudaSlice<f32>,
    pub dh2: CudaSlice<f32>,
    pub dh2_pre: CudaSlice<f32>,
    pub dh1: CudaSlice<f32>,
    pub dh1_pre: CudaSlice<f32>,
    pub dx: CudaSlice<f32>,
    pub loss: CudaSlice<f32>,
    pub d_token_emb: CudaSlice<f32>,
    pub d_pos_emb: CudaSlice<f32>,
    pub dw1: CudaSlice<f32>,
    pub db1: CudaSlice<f32>,
    pub dw2: CudaSlice<f32>,
    pub db2: CudaSlice<f32>,
    pub dw3: CudaSlice<f32>,
    pub db3: CudaSlice<f32>,
}

impl Workspace {
    pub fn new(backend: &Backend, model: &Model, batch: usize) -> Result<Self> {
        let input_dim = model.cfg.seq_len * model.cfg.n_embd;
        Ok(Self {
            tokens: backend.alloc_zeros_i32(batch * model.cfg.seq_len)?,
            targets: backend.alloc_zeros_i32(batch)?,
            x: backend.alloc_zeros(batch * input_dim)?,
            h1: backend.alloc_zeros(batch * model.cfg.hidden)?,
            h2: backend.alloc_zeros(batch * model.cfg.hidden)?,
            logits: backend.alloc_zeros(batch * model.cfg.vocab)?,
            dlogits: backend.alloc_zeros(batch * model.cfg.vocab)?,
            dh2: backend.alloc_zeros(batch * model.cfg.hidden)?,
            dh2_pre: backend.alloc_zeros(batch * model.cfg.hidden)?,
            dh1: backend.alloc_zeros(batch * model.cfg.hidden)?,
            dh1_pre: backend.alloc_zeros(batch * model.cfg.hidden)?,
            dx: backend.alloc_zeros(batch * input_dim)?,
            loss: backend.alloc_zeros(1)?,
            d_token_emb: backend.alloc_zeros(model.token_emb.len())?,
            d_pos_emb: backend.alloc_zeros(model.pos_emb.len())?,
            dw1: backend.alloc_zeros(model.w1.len())?,
            db1: backend.alloc_zeros(model.b1.len())?,
            dw2: backend.alloc_zeros(model.w2.len())?,
            db2: backend.alloc_zeros(model.b2.len())?,
            dw3: backend.alloc_zeros(model.w3.len())?,
            db3: backend.alloc_zeros(model.b3.len())?,
        })
    }
}

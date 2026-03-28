use anyhow::Result;
use cudarc::driver::CudaSlice;

use super::weights::Model;
use super::workspace::Workspace;
use crate::cuda::Backend;

const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const EPS: f32 = 1e-8;

pub struct State {
    pub step: usize,
    pub token_emb_m: CudaSlice<f32>,
    pub token_emb_v: CudaSlice<f32>,
    pub pos_emb_m: CudaSlice<f32>,
    pub pos_emb_v: CudaSlice<f32>,
    pub w1_m: CudaSlice<f32>,
    pub w1_v: CudaSlice<f32>,
    pub b1_m: CudaSlice<f32>,
    pub b1_v: CudaSlice<f32>,
    pub w2_m: CudaSlice<f32>,
    pub w2_v: CudaSlice<f32>,
    pub b2_m: CudaSlice<f32>,
    pub b2_v: CudaSlice<f32>,
    pub w3_m: CudaSlice<f32>,
    pub w3_v: CudaSlice<f32>,
    pub b3_m: CudaSlice<f32>,
    pub b3_v: CudaSlice<f32>,
}

impl State {
    pub fn new(backend: &Backend, model: &Model) -> Result<Self> {
        Ok(Self {
            step: 0,
            token_emb_m: backend.alloc_zeros(model.token_emb.len())?,
            token_emb_v: backend.alloc_zeros(model.token_emb.len())?,
            pos_emb_m: backend.alloc_zeros(model.pos_emb.len())?,
            pos_emb_v: backend.alloc_zeros(model.pos_emb.len())?,
            w1_m: backend.alloc_zeros(model.w1.len())?,
            w1_v: backend.alloc_zeros(model.w1.len())?,
            b1_m: backend.alloc_zeros(model.b1.len())?,
            b1_v: backend.alloc_zeros(model.b1.len())?,
            w2_m: backend.alloc_zeros(model.w2.len())?,
            w2_v: backend.alloc_zeros(model.w2.len())?,
            b2_m: backend.alloc_zeros(model.b2.len())?,
            b2_v: backend.alloc_zeros(model.b2.len())?,
            w3_m: backend.alloc_zeros(model.w3.len())?,
            w3_v: backend.alloc_zeros(model.w3.len())?,
            b3_m: backend.alloc_zeros(model.b3.len())?,
            b3_v: backend.alloc_zeros(model.b3.len())?,
        })
    }
}

pub fn step(model: &mut Model, opt: &mut State, ws: &Workspace, lr: f32, wd: f32) -> Result<()> {
    opt.step += 1;
    let bc1 = 1.0 - BETA1.powi(opt.step as i32);
    let bc2 = 1.0 - BETA2.powi(opt.step as i32);

    let lens = (
        model.token_emb.len(),
        model.pos_emb.len(),
        model.w1.len(),
        model.b1.len(),
        model.w2.len(),
        model.b2.len(),
        model.w3.len(),
        model.b3.len(),
    );

    model.backend.adamw(
        &mut model.token_emb,
        &ws.d_token_emb,
        &mut opt.token_emb_m,
        &mut opt.token_emb_v,
        lr,
        wd,
        BETA1,
        BETA2,
        EPS,
        bc1,
        bc2,
        lens.0,
    )?;
    model.backend.adamw(
        &mut model.pos_emb,
        &ws.d_pos_emb,
        &mut opt.pos_emb_m,
        &mut opt.pos_emb_v,
        lr,
        wd,
        BETA1,
        BETA2,
        EPS,
        bc1,
        bc2,
        lens.1,
    )?;
    model.backend.adamw(
        &mut model.w1,
        &ws.dw1,
        &mut opt.w1_m,
        &mut opt.w1_v,
        lr,
        wd,
        BETA1,
        BETA2,
        EPS,
        bc1,
        bc2,
        lens.2,
    )?;
    model.backend.adamw(
        &mut model.b1,
        &ws.db1,
        &mut opt.b1_m,
        &mut opt.b1_v,
        lr,
        0.0,
        BETA1,
        BETA2,
        EPS,
        bc1,
        bc2,
        lens.3,
    )?;
    model.backend.adamw(
        &mut model.w2,
        &ws.dw2,
        &mut opt.w2_m,
        &mut opt.w2_v,
        lr,
        wd,
        BETA1,
        BETA2,
        EPS,
        bc1,
        bc2,
        lens.4,
    )?;
    model.backend.adamw(
        &mut model.b2,
        &ws.db2,
        &mut opt.b2_m,
        &mut opt.b2_v,
        lr,
        0.0,
        BETA1,
        BETA2,
        EPS,
        bc1,
        bc2,
        lens.5,
    )?;
    model.backend.adamw(
        &mut model.w3,
        &ws.dw3,
        &mut opt.w3_m,
        &mut opt.w3_v,
        lr,
        wd,
        BETA1,
        BETA2,
        EPS,
        bc1,
        bc2,
        lens.6,
    )?;
    model.backend.adamw(
        &mut model.b3,
        &ws.db3,
        &mut opt.b3_m,
        &mut opt.b3_v,
        lr,
        0.0,
        BETA1,
        BETA2,
        EPS,
        bc1,
        bc2,
        lens.7,
    )?;
    Ok(())
}

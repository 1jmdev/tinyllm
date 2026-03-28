use anyhow::{Context, Result};
use cudarc::cublas::CudaBlas;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use std::sync::Arc;

use super::alloc;
use super::gemm;
use super::load::{self, Kernels};
use super::ops;

pub struct Backend {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    k: Kernels,
}

impl Backend {
    pub fn new() -> Result<Self> {
        let (ctx, stream, k) = load::init()?;
        let blas = CudaBlas::new(stream.clone()).context("creating cuBLAS handle")?;
        Ok(Self {
            ctx,
            stream,
            blas,
            k,
        })
    }

    pub fn alloc_zeros(&self, len: usize) -> Result<CudaSlice<f32>> {
        alloc::zeros_f32(&self.stream, len)
    }

    pub fn alloc_zeros_i32(&self, len: usize) -> Result<CudaSlice<i32>> {
        alloc::zeros_i32(&self.stream, len)
    }

    pub fn htod(&self, data: &[f32]) -> Result<CudaSlice<f32>> {
        alloc::htod_f32(&self.stream, data)
    }

    pub fn htod_i32(&self, data: &[i32]) -> Result<CudaSlice<i32>> {
        alloc::htod_i32(&self.stream, data)
    }

    pub fn dtoh(&self, data: &CudaSlice<f32>) -> Result<Vec<f32>> {
        alloc::dtoh_f32(&self.stream, data)
    }

    pub fn zero_f32(&self, buf: &mut CudaSlice<f32>) -> Result<()> {
        alloc::zero_buf(&self.stream, buf)
    }

    pub fn copy_i32(&self, src: &[i32], dst: &mut CudaSlice<i32>) -> Result<()> {
        alloc::copy_i32(&self.stream, src, dst)
    }

    pub fn sync(&self) -> Result<()> {
        self.ctx.synchronize().context("synchronizing CUDA context")
    }

    pub fn linear_forward(
        &self,
        x: &CudaSlice<f32>,
        batch: usize,
        in_dim: usize,
        weight: &CudaSlice<f32>,
        out_dim: usize,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        gemm::forward(&self.blas, x, batch, in_dim, weight, out_dim, out)
    }

    pub fn linear_backward_input(
        &self,
        dy: &CudaSlice<f32>,
        batch: usize,
        out_dim: usize,
        weight: &CudaSlice<f32>,
        in_dim: usize,
        dx: &mut CudaSlice<f32>,
    ) -> Result<()> {
        gemm::backward_input(&self.blas, dy, batch, out_dim, weight, in_dim, dx)
    }

    pub fn linear_backward_weight(
        &self,
        x: &CudaSlice<f32>,
        batch: usize,
        in_dim: usize,
        dy: &CudaSlice<f32>,
        out_dim: usize,
        dw: &mut CudaSlice<f32>,
    ) -> Result<()> {
        gemm::backward_weight(&self.blas, x, batch, in_dim, dy, out_dim, dw)
    }

    pub fn embedding_forward(
        &self,
        token_emb: &CudaSlice<f32>,
        pos_emb: &CudaSlice<f32>,
        tokens: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        batch: usize,
        seq: usize,
        emb: usize,
    ) -> Result<()> {
        ops::embedding_forward(
            &self.stream,
            &self.k.embedding_forward,
            token_emb,
            pos_emb,
            tokens,
            out,
            batch,
            seq,
            emb,
        )
    }

    pub fn embedding_backward(
        &self,
        dx: &CudaSlice<f32>,
        tokens: &CudaSlice<i32>,
        d_token: &mut CudaSlice<f32>,
        d_pos: &mut CudaSlice<f32>,
        batch: usize,
        seq: usize,
        emb: usize,
    ) -> Result<()> {
        ops::embedding_backward(
            &self.stream,
            &self.k.embedding_backward,
            dx,
            tokens,
            d_token,
            d_pos,
            batch,
            seq,
            emb,
        )
    }

    pub fn add_bias_tanh(
        &self,
        out: &mut CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        ops::add_bias_tanh(&self.stream, &self.k.add_bias_tanh, out, bias, rows, cols)
    }

    pub fn add_bias(
        &self,
        out: &mut CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        ops::add_bias(&self.stream, &self.k.add_bias, out, bias, rows, cols)
    }

    pub fn residual_bias_tanh(
        &self,
        out: &mut CudaSlice<f32>,
        residual: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        ops::residual_bias_tanh(
            &self.stream,
            &self.k.residual_bias_tanh,
            out,
            residual,
            bias,
            rows,
            cols,
        )
    }

    pub fn tanh_backward(
        &self,
        grad: &CudaSlice<f32>,
        activated: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        len: usize,
    ) -> Result<()> {
        ops::tanh_backward(
            &self.stream,
            &self.k.tanh_backward,
            grad,
            activated,
            out,
            len,
        )
    }

    pub fn add_inplace(
        &self,
        dst: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        len: usize,
    ) -> Result<()> {
        ops::add_inplace(&self.stream, &self.k.add_inplace, dst, src, len)
    }

    pub fn sum_rows(
        &self,
        inp: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        ops::sum_rows(&self.stream, &self.k.sum_rows, inp, out, rows, cols)
    }

    pub fn softmax_xent_backward(
        &self,
        logits: &CudaSlice<f32>,
        targets: &CudaSlice<i32>,
        dlogits: &mut CudaSlice<f32>,
        loss_out: &mut CudaSlice<f32>,
        batch: usize,
        vocab: usize,
    ) -> Result<()> {
        ops::softmax_xent_backward(
            &self.stream,
            &self.k.softmax_xent_backward,
            logits,
            targets,
            dlogits,
            loss_out,
            batch,
            vocab,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adamw(
        &self,
        param: &mut CudaSlice<f32>,
        grad: &CudaSlice<f32>,
        m: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        lr: f32,
        weight_decay: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        bc1: f32,
        bc2: f32,
        len: usize,
    ) -> Result<()> {
        ops::adamw(
            &self.stream,
            &self.k.adamw_update,
            param,
            grad,
            m,
            v,
            lr,
            weight_decay,
            beta1,
            beta2,
            eps,
            bc1,
            bc2,
            len,
        )
    }
}

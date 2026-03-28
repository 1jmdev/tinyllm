use anyhow::{Context, Result};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use std::sync::Arc;

fn launch_1d(n: usize) -> LaunchConfig {
    let threads = 256u32;
    LaunchConfig {
        grid_dim: ((n as u32).div_ceil(threads), 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

pub fn embedding_forward(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    token_emb: &CudaSlice<f32>,
    pos_emb: &CudaSlice<f32>,
    tokens: &CudaSlice<i32>,
    out: &mut CudaSlice<f32>,
    batch: usize,
    seq: usize,
    emb: usize,
) -> Result<()> {
    let cfg = launch_1d(batch * seq * emb);
    let (b, s, e) = (batch as i32, seq as i32, emb as i32);
    let mut launch = stream.launch_builder(func);
    launch
        .arg(token_emb)
        .arg(pos_emb)
        .arg(tokens)
        .arg(out)
        .arg(&b)
        .arg(&s)
        .arg(&e);
    unsafe { launch.launch(cfg) }
        .context("embedding_forward")
        .map(|_| ())
}

pub fn embedding_backward(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    dx: &CudaSlice<f32>,
    tokens: &CudaSlice<i32>,
    d_token: &mut CudaSlice<f32>,
    d_pos: &mut CudaSlice<f32>,
    batch: usize,
    seq: usize,
    emb: usize,
) -> Result<()> {
    let cfg = launch_1d(batch * seq * emb);
    let (b, s, e) = (batch as i32, seq as i32, emb as i32);
    let mut launch = stream.launch_builder(func);
    launch
        .arg(dx)
        .arg(tokens)
        .arg(d_token)
        .arg(d_pos)
        .arg(&b)
        .arg(&s)
        .arg(&e);
    unsafe { launch.launch(cfg) }
        .context("embedding_backward")
        .map(|_| ())
}

pub fn add_bias_tanh(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    out: &mut CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let cfg = launch_1d(rows * cols);
    let (r, c) = (rows as i32, cols as i32);
    let mut launch = stream.launch_builder(func);
    launch.arg(out).arg(bias).arg(&r).arg(&c);
    unsafe { launch.launch(cfg) }
        .context("add_bias_tanh")
        .map(|_| ())
}

pub fn add_bias(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    out: &mut CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let cfg = launch_1d(rows * cols);
    let (r, c) = (rows as i32, cols as i32);
    let mut launch = stream.launch_builder(func);
    launch.arg(out).arg(bias).arg(&r).arg(&c);
    unsafe { launch.launch(cfg) }
        .context("add_bias")
        .map(|_| ())
}

pub fn residual_bias_tanh(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    out: &mut CudaSlice<f32>,
    residual: &CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let cfg = launch_1d(rows * cols);
    let (r, c) = (rows as i32, cols as i32);
    let mut launch = stream.launch_builder(func);
    launch.arg(out).arg(residual).arg(bias).arg(&r).arg(&c);
    unsafe { launch.launch(cfg) }
        .context("residual_bias_tanh")
        .map(|_| ())
}

pub fn tanh_backward(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    grad: &CudaSlice<f32>,
    activated: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    len: usize,
) -> Result<()> {
    let cfg = launch_1d(len);
    let n = len as i32;
    let mut launch = stream.launch_builder(func);
    launch.arg(grad).arg(activated).arg(out).arg(&n);
    unsafe { launch.launch(cfg) }
        .context("tanh_backward")
        .map(|_| ())
}

pub fn add_inplace(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    dst: &mut CudaSlice<f32>,
    src: &CudaSlice<f32>,
    len: usize,
) -> Result<()> {
    let cfg = launch_1d(len);
    let n = len as i32;
    let mut launch = stream.launch_builder(func);
    launch.arg(dst).arg(src).arg(&n);
    unsafe { launch.launch(cfg) }
        .context("add_inplace")
        .map(|_| ())
}

pub fn sum_rows(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    inp: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let cfg = launch_1d(cols);
    let (r, c) = (rows as i32, cols as i32);
    let mut launch = stream.launch_builder(func);
    launch.arg(inp).arg(out).arg(&r).arg(&c);
    unsafe { launch.launch(cfg) }
        .context("sum_rows")
        .map(|_| ())
}

pub fn softmax_xent_backward(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    logits: &CudaSlice<f32>,
    targets: &CudaSlice<i32>,
    dlogits: &mut CudaSlice<f32>,
    loss_out: &mut CudaSlice<f32>,
    batch: usize,
    vocab: usize,
) -> Result<()> {
    let cfg = LaunchConfig {
        grid_dim: (batch as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let (b, v) = (batch as i32, vocab as i32);
    let mut launch = stream.launch_builder(func);
    launch
        .arg(logits)
        .arg(targets)
        .arg(dlogits)
        .arg(loss_out)
        .arg(&b)
        .arg(&v);
    unsafe { launch.launch(cfg) }
        .context("softmax_xent_backward")
        .map(|_| ())
}

#[allow(clippy::too_many_arguments)]
pub fn adamw(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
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
    let cfg = launch_1d(len);
    let n = len as i32;
    let mut launch = stream.launch_builder(func);
    launch
        .arg(param)
        .arg(grad)
        .arg(m)
        .arg(v)
        .arg(&lr)
        .arg(&weight_decay)
        .arg(&beta1)
        .arg(&beta2)
        .arg(&eps)
        .arg(&bc1)
        .arg(&bc2)
        .arg(&n);
    unsafe { launch.launch(cfg) }
        .context("adamw_update")
        .map(|_| ())
}

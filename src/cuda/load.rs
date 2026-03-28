use anyhow::{Context, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaStream};
use cudarc::nvrtc::compile_ptx;
use std::sync::Arc;

const EMBED_CU: &str = include_str!("../kernels/embed.cu");
const BIAS_CU: &str = include_str!("../kernels/bias.cu");
const LOSS_CU: &str = include_str!("../kernels/loss.cu");
const OPTIM_CU: &str = include_str!("../kernels/optim.cu");

pub struct Kernels {
    pub embedding_forward: CudaFunction,
    pub embedding_backward: CudaFunction,
    pub add_bias_tanh: CudaFunction,
    pub add_bias: CudaFunction,
    pub residual_bias_tanh: CudaFunction,
    pub tanh_backward: CudaFunction,
    pub add_inplace: CudaFunction,
    pub sum_rows: CudaFunction,
    pub softmax_xent_backward: CudaFunction,
    pub adamw_update: CudaFunction,
}

pub fn init() -> Result<(Arc<CudaContext>, Arc<CudaStream>, Kernels)> {
    let ctx = CudaContext::new(0).context("creating CUDA context")?;
    let stream = ctx.default_stream();
    let combined = format!("{EMBED_CU}\n{BIAS_CU}\n{LOSS_CU}\n{OPTIM_CU}");
    let ptx = compile_ptx(&combined).context("compiling CUDA kernels")?;
    let module = ctx.load_module(ptx).context("loading CUDA module")?;
    let kernels = Kernels {
        embedding_forward: module.load_function("embedding_forward")?,
        embedding_backward: module.load_function("embedding_backward")?,
        add_bias_tanh: module.load_function("add_bias_tanh")?,
        add_bias: module.load_function("add_bias")?,
        residual_bias_tanh: module.load_function("residual_bias_tanh")?,
        tanh_backward: module.load_function("tanh_backward")?,
        add_inplace: module.load_function("add_inplace")?,
        sum_rows: module.load_function("sum_rows")?,
        softmax_xent_backward: module.load_function("softmax_xent_backward")?,
        adamw_update: module.load_function("adamw_update")?,
    };
    Ok((ctx, stream, kernels))
}

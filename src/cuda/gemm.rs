use anyhow::{Context, Result};
use cudarc::cublas::{sys::cublasOperation_t, CudaBlas, Gemm, GemmConfig};
use cudarc::driver::CudaSlice;

pub fn forward(
    blas: &CudaBlas,
    x: &CudaSlice<f32>,
    batch: usize,
    in_dim: usize,
    weight: &CudaSlice<f32>,
    out_dim: usize,
    out: &mut CudaSlice<f32>,
) -> Result<()> {
    unsafe {
        blas.gemm(
            GemmConfig {
                transa: cublasOperation_t::CUBLAS_OP_N,
                transb: cublasOperation_t::CUBLAS_OP_N,
                m: out_dim as i32,
                n: batch as i32,
                k: in_dim as i32,
                alpha: 1.0,
                lda: out_dim as i32,
                ldb: in_dim as i32,
                beta: 0.0,
                ldc: out_dim as i32,
            },
            weight,
            x,
            out,
        )
    }
    .context("cuBLAS linear forward")
}

pub fn backward_input(
    blas: &CudaBlas,
    dy: &CudaSlice<f32>,
    batch: usize,
    out_dim: usize,
    weight: &CudaSlice<f32>,
    in_dim: usize,
    dx: &mut CudaSlice<f32>,
) -> Result<()> {
    unsafe {
        blas.gemm(
            GemmConfig {
                transa: cublasOperation_t::CUBLAS_OP_T,
                transb: cublasOperation_t::CUBLAS_OP_N,
                m: in_dim as i32,
                n: batch as i32,
                k: out_dim as i32,
                alpha: 1.0,
                lda: out_dim as i32,
                ldb: out_dim as i32,
                beta: 0.0,
                ldc: in_dim as i32,
            },
            weight,
            dy,
            dx,
        )
    }
    .context("cuBLAS linear backward input")
}

pub fn backward_weight(
    blas: &CudaBlas,
    x: &CudaSlice<f32>,
    batch: usize,
    in_dim: usize,
    dy: &CudaSlice<f32>,
    out_dim: usize,
    dw: &mut CudaSlice<f32>,
) -> Result<()> {
    unsafe {
        blas.gemm(
            GemmConfig {
                transa: cublasOperation_t::CUBLAS_OP_N,
                transb: cublasOperation_t::CUBLAS_OP_T,
                m: out_dim as i32,
                n: in_dim as i32,
                k: batch as i32,
                alpha: 1.0,
                lda: out_dim as i32,
                ldb: in_dim as i32,
                beta: 0.0,
                ldc: out_dim as i32,
            },
            dy,
            x,
            dw,
        )
    }
    .context("cuBLAS linear backward weight")
}

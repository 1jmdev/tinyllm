use anyhow::{Context, Result};
use cudarc::driver::{CudaSlice, CudaStream};
use std::sync::Arc;

pub fn zeros_f32(stream: &Arc<CudaStream>, len: usize) -> Result<CudaSlice<f32>> {
    stream
        .alloc_zeros::<f32>(len)
        .context("allocating device f32 buffer")
}

pub fn zeros_i32(stream: &Arc<CudaStream>, len: usize) -> Result<CudaSlice<i32>> {
    stream
        .alloc_zeros::<i32>(len)
        .context("allocating device i32 buffer")
}

pub fn htod_f32(stream: &Arc<CudaStream>, data: &[f32]) -> Result<CudaSlice<f32>> {
    stream.clone_htod(data).context("copying f32 to device")
}

pub fn htod_i32(stream: &Arc<CudaStream>, data: &[i32]) -> Result<CudaSlice<i32>> {
    stream.clone_htod(data).context("copying i32 to device")
}

pub fn dtoh_f32(stream: &Arc<CudaStream>, data: &CudaSlice<f32>) -> Result<Vec<f32>> {
    stream.clone_dtoh(data).context("copying f32 to host")
}

pub fn zero_buf(stream: &Arc<CudaStream>, buf: &mut CudaSlice<f32>) -> Result<()> {
    stream
        .memset_zeros(buf)
        .context("zeroing device f32 buffer")
}

pub fn copy_i32(stream: &Arc<CudaStream>, src: &[i32], dst: &mut CudaSlice<i32>) -> Result<()> {
    stream
        .memcpy_htod(src, dst)
        .context("copying i32 batch to device")
}

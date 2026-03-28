use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};

use super::config::Config;
use super::weights::Model;
use crate::cuda::Backend;
use crate::data::load_tokenizer;

const MAGIC: &[u8; 8] = b"TNYCUDA2";

pub fn save(model: &Model, path: &Path) -> Result<()> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)
            .with_context(|| format!("creating checkpoint directory {}", p.display()))?;
    }
    let mut f = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    f.write_all(MAGIC)?;
    write_u32(&mut f, model.cfg.vocab as u32)?;
    write_u32(&mut f, model.cfg.seq_len as u32)?;
    write_u32(&mut f, model.cfg.n_embd as u32)?;
    write_u32(&mut f, model.cfg.hidden as u32)?;
    write_gpu(&model.backend, &mut f, &model.token_emb)?;
    write_gpu(&model.backend, &mut f, &model.pos_emb)?;
    write_gpu(&model.backend, &mut f, &model.w1)?;
    write_gpu(&model.backend, &mut f, &model.b1)?;
    write_gpu(&model.backend, &mut f, &model.w2)?;
    write_gpu(&model.backend, &mut f, &model.b2)?;
    write_gpu(&model.backend, &mut f, &model.w3)?;
    write_gpu(&model.backend, &mut f, &model.b3)?;
    Ok(())
}

pub fn load(path: &Path, tok_path: &Path) -> Result<Model> {
    let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic != MAGIC {
        bail!("{} is not a valid tinyllm checkpoint", path.display());
    }
    let vocab = read_u32(&mut f)? as usize;
    let seq_len = read_u32(&mut f)? as usize;
    let n_embd = read_u32(&mut f)? as usize;
    let hidden = read_u32(&mut f)? as usize;

    let tokenizer = load_tokenizer(tok_path)?;
    let backend = Backend::new()?;
    let token_emb = backend.htod(&read_slice(&mut f)?)?;
    let pos_emb = backend.htod(&read_slice(&mut f)?)?;
    let w1 = backend.htod(&read_slice(&mut f)?)?;
    let b1 = backend.htod(&read_slice(&mut f)?)?;
    let w2 = backend.htod(&read_slice(&mut f)?)?;
    let b2 = backend.htod(&read_slice(&mut f)?)?;
    let w3 = backend.htod(&read_slice(&mut f)?)?;
    let b3 = backend.htod(&read_slice(&mut f)?)?;

    Ok(Model {
        backend,
        tokenizer,
        cfg: Config {
            vocab,
            seq_len,
            n_embd,
            hidden,
            seed: 0,
        },
        token_emb,
        pos_emb,
        w1,
        b1,
        w2,
        b2,
        w3,
        b3,
    })
}

fn write_gpu(
    backend: &Backend,
    f: &mut File,
    slice: &cudarc::driver::CudaSlice<f32>,
) -> Result<()> {
    let host = backend.dtoh(slice)?;
    write_u64(f, host.len() as u64)?;
    for v in host {
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_slice(f: &mut File) -> Result<Vec<f32>> {
    let len = read_u64(f)? as usize;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let mut buf = [0u8; 4];
        f.read_exact(&mut buf)?;
        out.push(f32::from_le_bytes(buf));
    }
    Ok(out)
}

fn write_u32(f: &mut File, v: u32) -> Result<()> {
    f.write_all(&v.to_le_bytes())?;
    Ok(())
}
fn write_u64(f: &mut File, v: u64) -> Result<()> {
    f.write_all(&v.to_le_bytes())?;
    Ok(())
}
fn read_u32(f: &mut File) -> Result<u32> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64(f: &mut File) -> Result<u64> {
    let mut b = [0u8; 8];
    f.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

use anyhow::{bail, Result};
use cudarc::driver::CudaSlice;
use rand::rngs::StdRng;
use rand::RngExt;
use rand::SeedableRng;
use std::path::Path;
use tokenizers::tokenizer::Tokenizer;

use super::checkpoint;
use super::config::Config;
use crate::cuda::Backend;

pub struct Model {
    pub backend: Backend,
    pub tokenizer: Tokenizer,
    pub cfg: Config,
    pub token_emb: CudaSlice<f32>,
    pub pos_emb: CudaSlice<f32>,
    pub w1: CudaSlice<f32>,
    pub b1: CudaSlice<f32>,
    pub w2: CudaSlice<f32>,
    pub b2: CudaSlice<f32>,
    pub w3: CudaSlice<f32>,
    pub b3: CudaSlice<f32>,
}

impl Model {
    pub fn new(cfg: Config, tokenizer: Tokenizer) -> Result<Self> {
        if cfg.seq_len == 0 || cfg.n_embd == 0 || cfg.hidden == 0 {
            bail!("seq-len, n-embd, and hidden must all be positive");
        }
        let backend = Backend::new()?;
        let mut rng = StdRng::seed_from_u64(cfg.seed);
        let input_dim = cfg.seq_len * cfg.n_embd;
        let token_emb = backend.htod(&rand_vec(cfg.vocab * cfg.n_embd, 0.08, &mut rng))?;
        let pos_emb = backend.htod(&rand_vec(cfg.seq_len * cfg.n_embd, 0.02, &mut rng))?;
        let w1 = backend.htod(&rand_vec(
            input_dim * cfg.hidden,
            (2.0 / input_dim as f32).sqrt(),
            &mut rng,
        ))?;
        let b1 = backend.htod(&vec![0.0f32; cfg.hidden])?;
        let w2 = backend.htod(&rand_vec(
            cfg.hidden * cfg.hidden,
            (2.0 / cfg.hidden as f32).sqrt(),
            &mut rng,
        ))?;
        let b2 = backend.htod(&vec![0.0f32; cfg.hidden])?;
        let w3 = backend.htod(&rand_vec(
            cfg.hidden * cfg.vocab,
            (1.0 / cfg.hidden as f32).sqrt(),
            &mut rng,
        ))?;
        let b3 = backend.htod(&vec![0.0f32; cfg.vocab])?;
        Ok(Self {
            backend,
            tokenizer,
            cfg,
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

    pub fn load(path: &Path, tok_path: &Path) -> Result<Self> {
        checkpoint::load(path, tok_path)
    }

    pub fn param_count(&self) -> usize {
        self.cfg.vocab * self.cfg.n_embd
            + self.cfg.seq_len * self.cfg.n_embd
            + self.cfg.seq_len * self.cfg.n_embd * self.cfg.hidden
            + self.cfg.hidden
            + self.cfg.hidden * self.cfg.hidden
            + self.cfg.hidden
            + self.cfg.hidden * self.cfg.vocab
            + self.cfg.vocab
    }
}

pub fn rand_vec(len: usize, scale: f32, rng: &mut StdRng) -> Vec<f32> {
    (0..len)
        .map(|_| (rng.random::<f32>() * 2.0 - 1.0) * scale)
        .collect()
}

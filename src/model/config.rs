use std::path::PathBuf;

#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub vocab: usize,
    pub seq_len: usize,
    pub n_embd: usize,
    pub hidden: usize,
    pub seed: u64,
}

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub eval_every: usize,
    pub eval_batches: usize,
    pub checkpoint: PathBuf,
    pub seed: u64,
}

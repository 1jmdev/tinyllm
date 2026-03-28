mod cuda;
mod data;
mod model;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

use crate::data::Dataset;
use crate::model::{Config, Model, TrainConfig};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Device {
    Cuda,
}

#[derive(Debug, Parser)]
#[command(author, version, about = "CUDA-only tiny language model trainer")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    Train {
        #[arg(long, default_value = "data/tinyshakespeare.txt")]
        data: PathBuf,
        #[arg(long, default_value = "artifacts/tokenizer.json")]
        tokenizer: PathBuf,
        #[arg(long, default_value = "artifacts/tinyllm.bin")]
        checkpoint: PathBuf,
        #[arg(long, value_enum, default_value_t = Device::Cuda)]
        device: Device,
        #[arg(long, default_value_t = 4096)]
        vocab_size: usize,
        #[arg(long, default_value_t = 10_000)]
        steps: usize,
        #[arg(long, default_value_t = 64)]
        batch_size: usize,
        #[arg(long, default_value_t = 128)]
        seq_len: usize,
        #[arg(long, default_value_t = 128)]
        n_embd: usize,
        #[arg(long, default_value_t = 512)]
        hidden: usize,
        #[arg(long, default_value_t = 3e-4)]
        lr: f32,
        #[arg(long, default_value_t = 0.1)]
        weight_decay: f32,
        #[arg(long, default_value_t = 500)]
        eval_every: usize,
        #[arg(long, default_value_t = 20)]
        eval_batches: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    Generate {
        #[arg(long, default_value = "artifacts/tinyllm.bin")]
        checkpoint: PathBuf,
        #[arg(long, default_value = "artifacts/tokenizer.json")]
        tokenizer: PathBuf,
        #[arg(long, default_value = "ROMEO:\n")]
        prompt: String,
        #[arg(long, default_value_t = 400)]
        tokens: usize,
        #[arg(long, default_value_t = 0.8)]
        temperature: f32,
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        #[arg(long, default_value_t = 7)]
        seed: u64,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Train {
            data,
            tokenizer,
            checkpoint,
            device: Device::Cuda,
            vocab_size,
            steps,
            batch_size,
            seq_len,
            n_embd,
            hidden,
            lr,
            weight_decay,
            eval_every,
            eval_batches,
            seed,
        } => {
            let dataset = Dataset::load_or_build(&data, &tokenizer, vocab_size)?;
            let actual_vocab = dataset.vocab_size();
            let mut m = Model::new(
                Config {
                    vocab: actual_vocab,
                    seq_len,
                    n_embd,
                    hidden,
                    seed,
                },
                dataset.tokenizer.clone(),
            )?;
            println!("vocab_size={actual_vocab}  params={}", m.param_count());
            model::train(
                &mut m,
                &dataset,
                TrainConfig {
                    steps,
                    batch_size,
                    lr,
                    weight_decay,
                    eval_every,
                    eval_batches,
                    checkpoint,
                    seed,
                },
            )?;
        }
        Command::Generate {
            checkpoint,
            tokenizer,
            prompt,
            tokens,
            temperature,
            top_k,
            seed,
        } => {
            let m = Model::load(&checkpoint, &tokenizer)?;
            let out = model::generate(&m, &prompt, tokens, temperature, top_k, seed)?;
            println!("{out}");
        }
    }
    Ok(())
}

use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use tokenizers::tokenizer::Tokenizer;

use super::tokenizer as tok;

const URL: &str =
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt";

pub struct Dataset {
    pub tokenizer: Tokenizer,
    train: Vec<usize>,
    val: Vec<usize>,
}

impl Dataset {
    /// Download text if needed, train a BPE tokenizer, encode the corpus.
    pub fn load_or_build(text_path: &Path, tok_path: &Path, vocab_size: usize) -> Result<Self> {
        // --- ensure text exists ---
        if !text_path.exists() {
            if let Some(p) = text_path.parent() {
                fs::create_dir_all(p).with_context(|| format!("creating {}", p.display()))?;
            }
            let text = reqwest::blocking::get(URL)
                .and_then(|r| r.error_for_status())
                .context("downloading tiny Shakespeare")?
                .text()
                .context("reading response")?;
            fs::write(text_path, &text)
                .with_context(|| format!("writing {}", text_path.display()))?;
        }

        // --- train tokenizer if not cached ---
        if !tok_path.exists() {
            if let Some(p) = tok_path.parent() {
                fs::create_dir_all(p).with_context(|| format!("creating {}", p.display()))?;
            }
            println!("training BPE tokenizer (vocab_size={vocab_size}) …");
            tok::train(text_path, vocab_size, tok_path)?;
            println!("tokenizer saved to {}", tok_path.display());
        }

        let tokenizer = tok::load(tok_path)?;
        let text = fs::read_to_string(text_path)
            .with_context(|| format!("reading {}", text_path.display()))?;
        Self::from_encoded(tokenizer, &text)
    }

    /// Build from an already-loaded tokenizer and raw text (used in tests).
    pub fn from_encoded(tokenizer: Tokenizer, text: &str) -> Result<Self> {
        if text.len() < 16 {
            bail!("dataset is too small");
        }
        let ids = tok::encode(&tokenizer, text)?;
        if ids.len() < 2 {
            bail!("tokenized dataset is too small");
        }
        let split = ids.len() * 9 / 10;
        let train = ids[..split].to_vec();
        let val = ids[split.saturating_sub(1)..].to_vec();
        Ok(Self {
            tokenizer,
            train,
            val,
        })
    }

    pub fn vocab_size(&self) -> usize {
        tok::vocab_size(&self.tokenizer)
    }

    pub fn train_data(&self) -> &[usize] {
        &self.train
    }

    pub fn val_data(&self) -> &[usize] {
        &self.val
    }
}

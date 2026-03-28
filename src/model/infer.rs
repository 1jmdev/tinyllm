use anyhow::{bail, Result};
use rand::rngs::StdRng;
use rand::RngExt;
use rand::SeedableRng;

use super::forward;
use super::weights::Model;
use crate::data::{decode, encode};

pub fn generate(
    model: &Model,
    prompt: &str,
    tokens: usize,
    temperature: f32,
    top_k: usize,
    seed: u64,
) -> Result<String> {
    if temperature <= 0.0 {
        bail!("temperature must be positive");
    }
    let prompt = unescape(prompt);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut context = if prompt.is_empty() {
        vec![0usize]
    } else {
        encode(&model.tokenizer, &prompt)?
    };

    let mut generated_ids: Vec<usize> = Vec::with_capacity(tokens);
    for _ in 0..tokens {
        let next = predict_next(model, &context, temperature, top_k, &mut rng)?;
        context.push(next);
        generated_ids.push(next);
    }

    // Decode prompt ids + generated ids together for clean BPE decoding.
    let prompt_ids = encode(&model.tokenizer, &prompt)?;
    let all_ids: Vec<usize> = prompt_ids.into_iter().chain(generated_ids).collect();
    decode(&model.tokenizer, &all_ids)
}

fn predict_next(
    model: &Model,
    context: &[usize],
    temperature: f32,
    top_k: usize,
    rng: &mut StdRng,
) -> Result<usize> {
    let mut padded = vec![0i32; model.cfg.seq_len];
    let keep = context.len().min(model.cfg.seq_len);
    for (dst, src) in padded[model.cfg.seq_len - keep..]
        .iter_mut()
        .zip(&context[context.len() - keep..])
    {
        *dst = *src as i32;
    }
    let tok_buf = model.backend.htod_i32(&padded)?;
    let mut x = model
        .backend
        .alloc_zeros(model.cfg.seq_len * model.cfg.n_embd)?;
    let mut h1 = model.backend.alloc_zeros(model.cfg.hidden)?;
    let mut h2 = model.backend.alloc_zeros(model.cfg.hidden)?;
    let mut logits = model.backend.alloc_zeros(model.cfg.vocab)?;
    forward::run(model, 1, &tok_buf, &mut x, &mut h1, &mut h2, &mut logits)?;
    model.backend.sync()?;
    let host = model.backend.dtoh(&logits)?;
    Ok(sample_logits(&host, temperature, top_k, rng))
}

fn sample_logits(logits: &[f32], temperature: f32, top_k: usize, rng: &mut StdRng) -> usize {
    let mut indexed: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, v)| (i, v / temperature))
        .collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    indexed.truncate(top_k.max(1).min(indexed.len()));
    let max = indexed
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    let probs: Vec<f32> = indexed.iter().map(|(_, v)| (*v - max).exp()).collect();
    let sum: f32 = probs.iter().sum();
    let mut draw = rng.random::<f32>() * sum;
    for ((idx, _), prob) in indexed.iter().zip(probs.iter()) {
        draw -= prob;
        if draw <= 0.0 {
            return *idx;
        }
    }
    indexed[0].0
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some(o) => {
                    out.push('\\');
                    out.push(o);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

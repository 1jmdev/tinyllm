use anyhow::{bail, Result};
use rand::rngs::StdRng;
use rand::RngExt;
use rand::SeedableRng;
use std::time::Instant;

use super::backward;
use super::checkpoint;
use super::config::TrainConfig;
use super::forward;
use super::optim;
use super::weights::Model;
use super::workspace::Workspace;
use crate::data::Dataset;

struct Batch {
    inputs: Vec<i32>,
    targets: Vec<i32>,
}

fn sample_batch(
    data: &[usize],
    batch_size: usize,
    seq_len: usize,
    rng: &mut StdRng,
) -> Result<Batch> {
    if data.len() <= seq_len {
        bail!("dataset split is too short for the configured seq-len");
    }
    let mut inputs = vec![0i32; batch_size * seq_len];
    let mut targets = vec![0i32; batch_size];
    for b in 0..batch_size {
        let start = rng.random_range(0..data.len() - seq_len - 1);
        for pos in 0..seq_len {
            inputs[b * seq_len + pos] = data[start + pos] as i32;
        }
        targets[b] = data[start + seq_len] as i32;
    }
    Ok(Batch { inputs, targets })
}

fn train_step(
    model: &mut Model,
    opt: &mut optim::State,
    ws: &mut Workspace,
    batch: usize,
    lr: f32,
    wd: f32,
) -> Result<f32> {
    backward::zero_grads(model, ws)?;
    forward::run(
        model,
        batch,
        &ws.tokens,
        &mut ws.x,
        &mut ws.h1,
        &mut ws.h2,
        &mut ws.logits,
    )?;
    model.backend.softmax_xent_backward(
        &ws.logits,
        &ws.targets,
        &mut ws.dlogits,
        &mut ws.loss,
        batch,
        model.cfg.vocab,
    )?;
    backward::run(model, batch, ws)?;
    optim::step(model, opt, ws, lr, wd)?;
    model.backend.sync()?;
    Ok(model.backend.dtoh(&ws.loss)?[0])
}

fn estimate_loss(
    model: &Model,
    data: &[usize],
    batch: usize,
    eval_batches: usize,
    rng: &mut StdRng,
) -> Result<f32> {
    let mut total = 0.0f32;
    let mut ws = Workspace::new(&model.backend, model, batch)?;
    for _ in 0..eval_batches.max(1) {
        let s = sample_batch(data, batch, model.cfg.seq_len, rng)?;
        model.backend.copy_i32(&s.inputs, &mut ws.tokens)?;
        model.backend.copy_i32(&s.targets, &mut ws.targets)?;
        model.backend.zero_f32(&mut ws.loss)?;
        forward::run(
            model,
            batch,
            &ws.tokens,
            &mut ws.x,
            &mut ws.h1,
            &mut ws.h2,
            &mut ws.logits,
        )?;
        model.backend.softmax_xent_backward(
            &ws.logits,
            &ws.targets,
            &mut ws.dlogits,
            &mut ws.loss,
            batch,
            model.cfg.vocab,
        )?;
        model.backend.sync()?;
        total += model.backend.dtoh(&ws.loss)?[0];
    }
    Ok(total / eval_batches.max(1) as f32)
}

pub fn run(model: &mut Model, dataset: &Dataset, cfg: TrainConfig) -> Result<()> {
    if dataset.train_data().len() <= model.cfg.seq_len {
        bail!(
            "dataset split is too short for seq-len {}",
            model.cfg.seq_len
        );
    }
    if cfg.steps == 0 || cfg.batch_size == 0 {
        bail!("steps and batch-size must be positive");
    }
    let mut opt = optim::State::new(&model.backend, model)?;
    let mut ws = Workspace::new(&model.backend, model, cfg.batch_size)?;
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let started = Instant::now();
    let mut running_loss = 0.0f32;

    for step in 1..=cfg.steps {
        let batch = sample_batch(
            dataset.train_data(),
            cfg.batch_size,
            model.cfg.seq_len,
            &mut rng,
        )?;
        model.backend.copy_i32(&batch.inputs, &mut ws.tokens)?;
        model.backend.copy_i32(&batch.targets, &mut ws.targets)?;
        let loss = train_step(
            model,
            &mut opt,
            &mut ws,
            cfg.batch_size,
            cfg.lr,
            cfg.weight_decay,
        )?;
        running_loss += loss;

        if step % cfg.eval_every == 0 || step == cfg.steps {
            let train_loss = running_loss / cfg.eval_every.max(1) as f32;
            let val_loss = estimate_loss(
                model,
                dataset.val_data(),
                cfg.batch_size,
                cfg.eval_batches,
                &mut rng,
            )?;
            let tokens = step * cfg.batch_size * model.cfg.seq_len;
            let elapsed = started.elapsed().as_secs_f32().max(1e-6);
            println!(
                "step {step:>6}/{:>6} train_loss={train_loss:.4} val_loss={val_loss:.4} tok/s={:.0}",
                cfg.steps, tokens as f32 / elapsed
            );
            running_loss = 0.0;
        }
    }

    checkpoint::save(model, &cfg.checkpoint)?;
    println!("saved checkpoint to {}", cfg.checkpoint.display());
    Ok(())
}

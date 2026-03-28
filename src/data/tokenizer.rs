use std::path::Path;

use anyhow::Result;
use tokenizers::decoders::DecoderWrapper;
use tokenizers::models::bpe::{BpeTrainerBuilder, BPE};
use tokenizers::normalizers::{NormalizerWrapper, NFC};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::processors::PostProcessorWrapper;
use tokenizers::tokenizer::Tokenizer;
use tokenizers::{AddedToken, TokenizerBuilder};

/// Train a BPE tokenizer on the given text file and save it to `out`.
pub fn train(text_path: &Path, vocab_size: usize, out: &Path) -> Result<()> {
    let trainer = BpeTrainerBuilder::new()
        .vocab_size(vocab_size)
        .min_frequency(2)
        .show_progress(true)
        .special_tokens(vec![
            AddedToken::from("<unk>".to_string(), true),
            AddedToken::from("<pad>".to_string(), true),
        ])
        .build();

    let mut tokenizer = TokenizerBuilder::new()
        .with_model(BPE::default())
        .with_normalizer(Some(NormalizerWrapper::NFC(NFC)))
        .with_pre_tokenizer(Some(PreTokenizerWrapper::ByteLevel(ByteLevel::default())))
        .with_post_processor(Some(PostProcessorWrapper::ByteLevel(
            tokenizers::processors::byte_level::ByteLevel::default(),
        )))
        .with_decoder(Some(DecoderWrapper::ByteLevel(
            tokenizers::decoders::byte_level::ByteLevel::default(),
        )))
        .build()
        .map_err(|e| anyhow::anyhow!("building tokenizer: {e}"))?;

    tokenizer
        .train_from_files(
            &mut trainer.clone(),
            vec![text_path.to_string_lossy().into_owned()],
        )
        .map_err(|e| anyhow::anyhow!("training tokenizer: {e}"))?
        .save(out, false)
        .map_err(|e| anyhow::anyhow!("saving tokenizer: {e}"))?;

    Ok(())
}

/// Load a previously saved tokenizer from `path`.
pub fn load(path: &Path) -> Result<Tokenizer> {
    Tokenizer::from_file(path)
        .map_err(|e| anyhow::anyhow!("loading tokenizer from {}: {e}", path.display()))
}

/// Encode text to token ids.
pub fn encode(tok: &Tokenizer, text: &str) -> Result<Vec<usize>> {
    let enc = tok
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!("encoding text: {e}"))?;
    Ok(enc.get_ids().iter().map(|&id| id as usize).collect())
}

/// Decode token ids back to text.
pub fn decode(tok: &Tokenizer, ids: &[usize]) -> Result<String> {
    let u32_ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
    tok.decode(&u32_ids, true)
        .map_err(|e| anyhow::anyhow!("decoding ids: {e}"))
}

/// Vocab size of the loaded tokenizer.
pub fn vocab_size(tok: &Tokenizer) -> usize {
    tok.get_vocab_size(true)
}

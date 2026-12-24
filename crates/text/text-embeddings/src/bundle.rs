//! Files of a local model bundle and the facts its `config.json` states.

use std::fs;
use std::path::{Path, PathBuf};

use model_runtime::ModelBundle;
use serde_json::Value;
use text_core::{DetectError, Result};

use crate::invalid_argument;

pub(crate) fn required_bundle_file(bundle: &ModelBundle, remote_path: &str) -> Result<PathBuf> {
    bundle.file_path(remote_path).ok_or_else(|| {
        invalid_argument(format!(
            "model bundle `{}` is missing required file `{remote_path}`",
            bundle.manifest.name
        ))
    })
}

pub(crate) fn first_bundle_file_with_extension(
    bundle: &ModelBundle,
    extension: &str,
) -> Option<PathBuf> {
    bundle
        .manifest
        .files
        .keys()
        .find(|path| {
            Path::new(path).extension().and_then(|value| value.to_str()) == Some(extension)
        })
        .and_then(|path| bundle.file_path(path))
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
pub(crate) fn bundle_files_with_extension(bundle: &ModelBundle, extension: &str) -> Vec<PathBuf> {
    bundle
        .manifest
        .files
        .keys()
        .filter(|path| {
            Path::new(path).extension().and_then(|value| value.to_str()) == Some(extension)
        })
        .filter_map(|path| bundle.file_path(path))
        .collect::<Vec<_>>()
}

pub(crate) fn embedding_dimensions_from_config_path(config_path: &Path) -> Result<Option<usize>> {
    Ok(embedding_dimensions_from_config(&read_json(config_path)?))
}

pub(crate) fn embedding_dimensions_from_config(config: &Value) -> Option<usize> {
    config
        .get("hidden_size")
        .or_else(|| config.get("dim"))
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
}

pub(crate) fn model_max_tokens_from_config_path(config_path: &Path) -> Result<Option<usize>> {
    Ok(model_max_tokens_from_config(&read_json(config_path)?))
}

pub(crate) fn model_max_tokens_from_config(config: &Value) -> Option<usize> {
    let positions = config
        .get("max_position_embeddings")
        .or_else(|| config.get("max_seq_len"))
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())?;
    // RoBERTa-family position ids start after the padding id (`pad_token_id + 1`), so
    // 514 position embeddings hold 512 tokens.
    if matches!(
        config.get("model_type").and_then(Value::as_str),
        Some("xlm-roberta" | "roberta")
    ) {
        let offset = config
            .get("pad_token_id")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(1)
            + 1;
        return positions.checked_sub(offset);
    }
    Some(positions)
}

pub(crate) fn read_json(path: &Path) -> Result<Value> {
    let data = fs::read(path)?;
    serde_json::from_slice(&data).map_err(|err| {
        DetectError::Source(format!("failed to parse JSON `{}`: {err}", path.display()))
    })
}

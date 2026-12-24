//! Candle sentence-embedding session: architecture detection, weight loading and
//! batched execution.

use std::path::PathBuf;

use candle_core::{DType as CandleDType, Device as CandleDevice, Tensor as CandleTensor};
use candle_nn::VarBuilder as CandleVarBuilder;
use candle_transformers::models::{
    bert as candle_bert, distilbert as candle_distilbert, qwen3 as candle_qwen3,
    xlm_roberta as candle_xlm_roberta,
};
use model_runtime::ModelBundle;
use serde_json::Value;
use text_core::{AnnotationProvenance, DetectError, Result};

use crate::bundle::{
    bundle_files_with_extension, embedding_dimensions_from_config, model_max_tokens_from_config,
    read_json, required_bundle_file,
};
use crate::tokenizer::{TokenizedText, TokenizerBundle};
use crate::{
    invalid_argument, pool_embedding_output, DenseVector, EmbeddingInputKind, EmbeddingModelInfo,
    EmbeddingPrompts, PoolingStrategy, SentenceEmbedder, TextEmbeddingBackend,
    TextEmbeddingBackendKind, TextEmbeddingMetadata,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CandleEmbeddingArchitecture {
    Bert,
    DistilBert,
    XlmRoberta,
    Qwen3,
}

/// Sequences per forward pass in the batched [`CandleTextEmbedder`] path.
pub const CANDLE_EMBEDDING_BATCH_SIZE: usize = 16;

#[derive(Clone)]
/// Candle sentence-embedding session.
///
/// The weights are loaded once in [`CandleTextEmbedder::from_bundle`] and reused by every
/// call; clones share them. The session is `Send + Sync`.
pub struct CandleTextEmbedder {
    tokenizer: TokenizerBundle,
    pooling: PoolingStrategy,
    normalize: bool,
    model_name: String,
    dimensions: Option<usize>,
    max_tokens: Option<usize>,
    revision: Option<String>,
    prompts: EmbeddingPrompts,
    model: std::sync::Arc<CandleEmbeddingModel>,
}

impl std::fmt::Debug for CandleTextEmbedder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CandleTextEmbedder")
            .field("tokenizer", &self.tokenizer)
            .field("pooling", &self.pooling)
            .field("normalize", &self.normalize)
            .field("model_name", &self.model_name)
            .field("dimensions", &self.dimensions)
            .field("max_tokens", &self.max_tokens)
            .field("revision", &self.revision)
            .field("prompts", &self.prompts)
            .field("architecture", &self.model.architecture)
            .field("device", &self.model.device)
            .finish()
    }
}

enum CandleEmbeddingEncoder {
    Bert(candle_bert::BertModel),
    DistilBert(candle_distilbert::DistilBertModel),
    XlmRoberta(candle_xlm_roberta::XLMRobertaModel),
    /// Causal decoder. `forward` takes `&mut self` for its KV cache, so every call
    /// runs on a clone of this never-run model (clones share the weights).
    Qwen3(candle_qwen3::Model),
}

struct CandleEmbeddingModel {
    architecture: CandleEmbeddingArchitecture,
    encoder: CandleEmbeddingEncoder,
    device: CandleDevice,
    /// Token id used to pad shorter sequences in a batch.
    pad_token_id: u32,
}

impl CandleTextEmbedder {
    /// Loads the model from a bundle onto the default device (CUDA when this build and
    /// machine support it, otherwise the CPU).
    pub fn from_bundle(bundle: ModelBundle) -> Result<Self> {
        let device = CandleDevice::cuda_if_available(0).unwrap_or(CandleDevice::Cpu);
        Self::from_bundle_on(bundle, device)
    }

    /// Loads the model from a bundle onto `device`.
    pub fn from_bundle_on(bundle: ModelBundle, device: CandleDevice) -> Result<Self> {
        let config_path = required_bundle_file(&bundle, "config.json")?;
        let tokenizer_path = required_bundle_file(&bundle, "tokenizer.json")?;
        let config = read_json(&config_path)?;
        let mut model_paths = bundle_files_with_extension(&bundle, "safetensors");
        if model_paths.is_empty() {
            model_paths = bundle_files_with_extension(&bundle, "bin");
        }
        if model_paths.is_empty() {
            return Err(invalid_argument(
                "Candle text bundles must contain a `.safetensors` or PyTorch `.bin` model file",
            ));
        }
        let architecture = embedding_architecture_from_config(&config)?;
        let model = load_candle_embedder(&config, &model_paths, architecture, device)?;
        Ok(Self {
            tokenizer: tokenizer_with_model_limit(TokenizerBundle::new(tokenizer_path), &config),
            pooling: PoolingStrategy::Mean,
            normalize: true,
            revision: Some(bundle.manifest.revision.clone()),
            prompts: EmbeddingPrompts::none(),
            model_name: bundle.manifest.name,
            dimensions: embedding_dimensions_from_config(&config),
            max_tokens: model_max_tokens_from_config(&config),
            model: std::sync::Arc::new(model),
        })
    }

    /// Returns pooling.
    pub fn pooling(mut self, pooling: PoolingStrategy) -> Self {
        self.pooling = pooling;
        self
    }

    /// Normalizes this value.
    pub fn normalize(mut self, normalize: bool) -> Self {
        self.normalize = normalize;
        self
    }

    /// Sets the per-role prefixes the model expects (see [`EmbeddingInputKind`]).
    pub fn prompts(mut self, prompts: EmbeddingPrompts) -> Self {
        self.prompts = prompts;
        self
    }

    /// Sets the model id reported in [`EmbeddingModelInfo`] (defaults to the bundle name).
    pub fn model_name(mut self, model_name: impl Into<String>) -> Self {
        self.model_name = model_name.into();
        self
    }

    /// The per-role prefixes applied before tokenization.
    pub fn embedding_prompts(&self) -> &EmbeddingPrompts {
        &self.prompts
    }

    /// Returns embed tokenized.
    pub fn embed_tokenized(&self, tokens: &TokenizedText) -> Result<DenseVector> {
        let mut vectors = self.embed_tokenized_batch(&[tokens])?;
        vectors
            .pop()
            .ok_or_else(|| invalid_argument("Candle embedder returned no vector"))
    }

    /// Embeds tokenized texts, padding up to [`CANDLE_EMBEDDING_BATCH_SIZE`] of them into one
    /// forward pass. Returns one vector per input, in input order; vectors match per-text
    /// [`Self::embed_tokenized`] except in the last float bits.
    pub fn embed_tokenized_batch(&self, inputs: &[&TokenizedText]) -> Result<Vec<DenseVector>> {
        // Batch sequences of similar length together to keep padding small.
        let mut order = (0..inputs.len()).collect::<Vec<_>>();
        order.sort_by_key(|&index| inputs[index].input_ids.len());
        let mut results = vec![None; inputs.len()];
        // The causal decoder has no padding mask, so it runs one sequence per pass.
        let batch_size = if self.model.architecture == CandleEmbeddingArchitecture::Qwen3 {
            1
        } else {
            CANDLE_EMBEDDING_BATCH_SIZE
        };
        for chunk in order.chunks(batch_size) {
            let batch = chunk.iter().map(|&index| inputs[index]).collect::<Vec<_>>();
            let (values, sequence, hidden) = self.model.forward(&batch)?;
            for (row, &index) in chunk.iter().enumerate() {
                let tokens = inputs[index];
                let length = tokens.input_ids.len();
                let start = row * sequence * hidden;
                results[index] = Some(pool_embedding_output(
                    &values[start..start + length * hidden],
                    &[length, hidden],
                    &tokens.attention_mask,
                    self.pooling,
                    self.normalize,
                )?);
            }
        }
        Ok(results.into_iter().flatten().collect())
    }
}

impl TextEmbeddingBackend for CandleTextEmbedder {
    fn embed_text(&self, text: &str) -> Result<DenseVector> {
        let tokens = self
            .tokenizer
            .tokenize(&self.prompts.apply(EmbeddingInputKind::Symmetric, text))?;
        self.embed_tokenized(&tokens)
    }

    /// Pads up to [`CANDLE_EMBEDDING_BATCH_SIZE`] texts into one forward pass; vectors match
    /// per-text [`TextEmbeddingBackend::embed_text`] except in the last float bits.
    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<DenseVector>> {
        self.embed_inputs(texts, EmbeddingInputKind::Symmetric)
    }

    fn embed_inputs(&self, texts: &[&str], kind: EmbeddingInputKind) -> Result<Vec<DenseVector>> {
        let tokens = texts
            .iter()
            .map(|text| self.tokenizer.tokenize(&self.prompts.apply(kind, text)))
            .collect::<Result<Vec<_>>>()?;
        self.embed_tokenized_batch(&tokens.iter().collect::<Vec<_>>())
    }

    fn metadata(&self) -> TextEmbeddingMetadata {
        TextEmbeddingMetadata {
            backend: TextEmbeddingBackendKind::Candle,
            provenance: AnnotationProvenance::Model,
            model_name: Some(self.model_name.clone()),
            dimensions: self.dimensions,
        }
    }

    fn model_info(&self) -> EmbeddingModelInfo {
        EmbeddingModelInfo {
            model_name: self.model_name.clone(),
            backend: TextEmbeddingBackendKind::Candle,
            dimensions: self.dimensions.unwrap_or(0),
            normalized: self.normalize,
            max_tokens: self.max_tokens.or(self.tokenizer.max_length),
            revision: self.revision.clone(),
            pooling: Some(self.pooling),
        }
    }
}

impl SentenceEmbedder for CandleTextEmbedder {}

fn embedding_architecture_from_config(config: &Value) -> Result<CandleEmbeddingArchitecture> {
    let architectures = architectures_from_config(config);
    if architectures.contains(&"DistilBertModel") {
        return Ok(CandleEmbeddingArchitecture::DistilBert);
    }
    if architectures
        .iter()
        .any(|architecture| matches!(*architecture, "BertModel" | "SentenceTransformer"))
    {
        return Ok(CandleEmbeddingArchitecture::Bert);
    }
    if architectures.contains(&"XLMRobertaModel") {
        return Ok(CandleEmbeddingArchitecture::XlmRoberta);
    }
    if architectures
        .iter()
        .any(|architecture| matches!(*architecture, "Qwen3ForCausalLM" | "Qwen3Model"))
    {
        return Ok(CandleEmbeddingArchitecture::Qwen3);
    }
    Err(invalid_argument(format!(
        "unsupported Candle text architecture {}; supported: BertModel, DistilBertModel, SentenceTransformer, XLMRobertaModel, Qwen3ForCausalLM, Qwen3Model",
        if architectures.is_empty() {
            "<missing>".to_string()
        } else {
            architectures.join(", ")
        },
    )))
}

fn architectures_from_config(config: &Value) -> Vec<&str> {
    config
        .get("architectures")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
}

fn pad_token_id_from_config(config: &Value) -> u32 {
    config
        .get("pad_token_id")
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .unwrap_or(0)
}

fn tokenizer_with_model_limit(tokenizer: TokenizerBundle, config: &Value) -> TokenizerBundle {
    match model_max_tokens_from_config(config) {
        Some(max_tokens) => tokenizer.max_length(max_tokens),
        None => tokenizer,
    }
}

fn load_candle_embedder(
    config: &Value,
    model_paths: &[PathBuf],
    architecture: CandleEmbeddingArchitecture,
    device: CandleDevice,
) -> Result<CandleEmbeddingModel> {
    let vb = candle_var_builder(model_paths, &device)?;
    let prefixes = model_prefix_candidates(config);
    let encoder = match architecture {
        CandleEmbeddingArchitecture::Bert => {
            let config: candle_bert::Config =
                serde_json::from_value(config.clone()).map_err(|err| {
                    invalid_argument(format!("failed to parse BERT config for Candle: {err}"))
                })?;
            CandleEmbeddingEncoder::Bert(load_candle_bert_model(&vb, &config, &prefixes)?)
        }
        CandleEmbeddingArchitecture::DistilBert => {
            let config: candle_distilbert::Config = serde_json::from_value(config.clone())
                .map_err(|err| {
                    invalid_argument(format!(
                        "failed to parse DistilBERT config for Candle: {err}"
                    ))
                })?;
            CandleEmbeddingEncoder::DistilBert(load_candle_distilbert_model(
                &vb, &config, &prefixes,
            )?)
        }
        CandleEmbeddingArchitecture::XlmRoberta => {
            let config: candle_xlm_roberta::Config = serde_json::from_value(config.clone())
                .map_err(|err| {
                    invalid_argument(format!(
                        "failed to parse XLM-RoBERTa config for Candle: {err}"
                    ))
                })?;
            CandleEmbeddingEncoder::XlmRoberta(load_candle_xlm_roberta_model(
                &vb, &config, &prefixes,
            )?)
        }
        CandleEmbeddingArchitecture::Qwen3 => {
            let config: candle_qwen3::Config =
                serde_json::from_value(config.clone()).map_err(|err| {
                    invalid_argument(format!("failed to parse Qwen3 config for Candle: {err}"))
                })?;
            // Qwen3-Embedding checkpoints store the bare decoder (`embed_tokens.*`,
            // `layers.*`); Candle's model expects the causal-LM layout (`model.*`).
            let vb = if vb.contains_tensor("model.embed_tokens.weight") {
                vb
            } else {
                vb.rename_f(|name| name.strip_prefix("model.").unwrap_or(name).to_string())
            };
            CandleEmbeddingEncoder::Qwen3(
                candle_qwen3::Model::new(&config, vb).map_err(candle_error)?,
            )
        }
    };
    Ok(CandleEmbeddingModel {
        architecture,
        encoder,
        device,
        pad_token_id: pad_token_id_from_config(config),
    })
}

fn load_candle_xlm_roberta_model(
    vb: &CandleVarBuilder<'_>,
    config: &candle_xlm_roberta::Config,
    prefixes: &[String],
) -> Result<candle_xlm_roberta::XLMRobertaModel> {
    let mut last_error = None;
    for prefix in prefixes {
        let model_vb = if prefix.is_empty() {
            vb.clone()
        } else {
            vb.pp(prefix)
        };
        match candle_xlm_roberta::XLMRobertaModel::new(config, model_vb) {
            Ok(model) => return Ok(model),
            Err(err) => last_error = Some(err.to_string()),
        }
    }
    Err(DetectError::Source(format!(
        "failed to load Candle XLM-RoBERTa model for prefixes [{}]{}",
        prefixes.join(", "),
        last_error.map(|err| format!(": {err}")).unwrap_or_default()
    )))
}

impl CandleEmbeddingModel {
    /// Runs one padded batch; returns row-major hidden states `[batch, sequence, hidden]`
    /// plus the padded sequence length and hidden size.
    fn forward(&self, batch: &[&TokenizedText]) -> Result<(Vec<f32>, usize, usize)> {
        let sequence = batch
            .iter()
            .map(|tokens| tokens.input_ids.len())
            .max()
            .unwrap_or(0);
        let device = &self.device;
        let input_ids = candle_input_ids(batch, sequence, self.pad_token_id, device)?;
        let sequence_output = match &self.encoder {
            CandleEmbeddingEncoder::XlmRoberta(model) => {
                let token_type_ids = candle_token_type_ids(batch, sequence, device)?;
                let attention_mask = candle_attention_mask_keep(batch, sequence, device)?;
                model
                    .forward(
                        &input_ids,
                        &attention_mask,
                        &token_type_ids,
                        None,
                        None,
                        None,
                    )
                    .map_err(candle_error)?
            }
            CandleEmbeddingEncoder::Qwen3(model) => {
                if batch.len() != 1 {
                    return Err(invalid_argument(
                        "the Qwen3 embedder runs one sequence per forward pass",
                    ));
                }
                model.clone().forward(&input_ids, 0).map_err(candle_error)?
            }
            CandleEmbeddingEncoder::Bert(model) => {
                let token_type_ids = candle_token_type_ids(batch, sequence, device)?;
                let attention_mask = candle_attention_mask_keep(batch, sequence, device)?;
                model
                    .forward(&input_ids, &token_type_ids, Some(&attention_mask))
                    .map_err(candle_error)?
            }
            CandleEmbeddingEncoder::DistilBert(model) => {
                let attention_mask = candle_attention_mask_distil(batch, sequence, device)?;
                model
                    .forward(&input_ids, &attention_mask)
                    .map_err(candle_error)?
            }
        };
        let hidden = sequence_output.dims().last().copied().unwrap_or(0);
        let values = sequence_output
            .flatten_all()
            .map_err(candle_error)?
            .to_vec1::<f32>()
            .map_err(candle_error)?;
        Ok((values, sequence, hidden))
    }
}

fn candle_var_builder<'a>(
    model_paths: &'a [PathBuf],
    device: &CandleDevice,
) -> Result<CandleVarBuilder<'a>> {
    if let [path] = model_paths {
        if path.extension().and_then(|value| value.to_str()) == Some("bin") {
            return CandleVarBuilder::from_pth(path, CandleDType::F32, device)
                .map_err(candle_error);
        }
    }
    let paths = model_paths
        .iter()
        .map(|path| path.as_path())
        .collect::<Vec<_>>();
    unsafe { CandleVarBuilder::from_mmaped_safetensors(&paths, CandleDType::F32, device) }
        .map_err(candle_error)
}

fn load_candle_bert_model(
    vb: &CandleVarBuilder<'_>,
    config: &candle_bert::Config,
    prefixes: &[String],
) -> Result<candle_bert::BertModel> {
    let mut last_error = None;
    for prefix in prefixes {
        let model_vb = if prefix.is_empty() {
            vb.clone()
        } else {
            vb.pp(prefix)
        };
        match candle_bert::BertModel::load(model_vb, config) {
            Ok(model) => return Ok(model),
            Err(err) => last_error = Some(err.to_string()),
        }
    }
    Err(DetectError::Source(format!(
        "failed to load Candle BERT model for prefixes [{}]{}",
        prefixes.join(", "),
        last_error.map(|err| format!(": {err}")).unwrap_or_default()
    )))
}

fn load_candle_distilbert_model(
    vb: &CandleVarBuilder<'_>,
    config: &candle_distilbert::Config,
    prefixes: &[String],
) -> Result<candle_distilbert::DistilBertModel> {
    let mut last_error = None;
    for prefix in prefixes {
        let model_vb = if prefix.is_empty() {
            vb.clone()
        } else {
            vb.pp(prefix)
        };
        match candle_distilbert::DistilBertModel::load(model_vb, config) {
            Ok(model) => return Ok(model),
            Err(err) => last_error = Some(err.to_string()),
        }
    }
    Err(DetectError::Source(format!(
        "failed to load Candle DistilBERT model for prefixes [{}]{}",
        prefixes.join(", "),
        last_error.map(|err| format!(": {err}")).unwrap_or_default()
    )))
}

fn model_prefix_candidates(config: &Value) -> Vec<String> {
    let mut prefixes = Vec::new();
    push_unique_string(&mut prefixes, String::new());
    if let Some(model_type) = config.get("model_type").and_then(Value::as_str) {
        push_unique_string(&mut prefixes, model_type.to_string());
    }
    push_unique_string(&mut prefixes, "bert".to_string());
    push_unique_string(&mut prefixes, "roberta".to_string());
    push_unique_string(&mut prefixes, "distilbert".to_string());
    push_unique_string(&mut prefixes, "0.auto_model".to_string());
    push_unique_string(&mut prefixes, "auto_model".to_string());
    push_unique_string(&mut prefixes, "model".to_string());
    prefixes
}

fn push_unique_string(values: &mut Vec<String>, value: String) {
    if !values.iter().any(|existing| existing == &value) {
        values.push(value);
    }
}

/// Stacks one row per sequence into `[batch, sequence]`, padding each row with `pad`.
fn padded_rows<T: Copy>(
    batch: &[&TokenizedText],
    sequence: usize,
    pad: T,
    row: impl Fn(&TokenizedText) -> Result<Vec<T>>,
) -> Result<Vec<T>> {
    let mut values = Vec::with_capacity(batch.len() * sequence);
    for tokens in batch {
        let mut cells = row(tokens)?;
        cells.resize(sequence, pad);
        values.extend(cells);
    }
    Ok(values)
}

fn u32_ids(values: &[i64], what: &str) -> Result<Vec<u32>> {
    values
        .iter()
        .map(|value| {
            u32::try_from(*value).map_err(|_| {
                invalid_argument(format!(
                    "tokenizer produced an out-of-range {what} for Candle: {value}"
                ))
            })
        })
        .collect()
}

fn candle_input_ids(
    batch: &[&TokenizedText],
    sequence: usize,
    pad_token_id: u32,
    device: &CandleDevice,
) -> Result<CandleTensor> {
    let values = padded_rows(batch, sequence, pad_token_id, |tokens| {
        u32_ids(&tokens.input_ids, "input id")
    })?;
    CandleTensor::from_vec(values, (batch.len(), sequence), device).map_err(candle_error)
}

fn candle_token_type_ids(
    batch: &[&TokenizedText],
    sequence: usize,
    device: &CandleDevice,
) -> Result<CandleTensor> {
    let values = padded_rows(batch, sequence, 0_u32, |tokens| {
        match &tokens.token_type_ids {
            Some(values) => u32_ids(values, "token type id"),
            None => Ok(vec![0_u32; tokens.input_ids.len()]),
        }
    })?;
    CandleTensor::from_vec(values, (batch.len(), sequence), device).map_err(candle_error)
}

/// BERT mask: 1 attends, 0 (padding included) is masked.
fn candle_attention_mask_keep(
    batch: &[&TokenizedText],
    sequence: usize,
    device: &CandleDevice,
) -> Result<CandleTensor> {
    let values = padded_rows(batch, sequence, 0_u32, |tokens| {
        Ok(tokens
            .attention_mask
            .iter()
            .map(|value| u32::from(*value != 0))
            .collect())
    })?;
    CandleTensor::from_vec(values, (batch.len(), sequence), device).map_err(candle_error)
}

/// DistilBERT mask: 1 is masked (padding included), shaped `[batch, 1, 1, sequence]` so it
/// broadcasts over heads and query positions.
fn candle_attention_mask_distil(
    batch: &[&TokenizedText],
    sequence: usize,
    device: &CandleDevice,
) -> Result<CandleTensor> {
    let values = padded_rows(batch, sequence, 1_u8, |tokens| {
        Ok(tokens
            .attention_mask
            .iter()
            .map(|value| u8::from(*value == 0))
            .collect())
    })?;
    CandleTensor::from_vec(values, (batch.len(), 1, 1, sequence), device).map_err(candle_error)
}

fn candle_error(error: candle_core::Error) -> DetectError {
    DetectError::Source(format!("Candle runtime error: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "candle", feature = "model-bundles"))]
    #[test]
    fn candle_embedder_session_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<CandleTextEmbedder>();
    }
}

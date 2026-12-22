//! Linguistics-owned execution glue for local token-classification models.

use std::collections::BTreeMap;
#[cfg(all(feature = "candle", feature = "model-bundles"))]
use std::path::Path;
#[cfg(all(feature = "candle", feature = "model-bundles"))]
use std::path::PathBuf;

#[cfg(all(feature = "candle", feature = "model-bundles"))]
use candle_core::{DType as CandleDType, Device as CandleDevice, Tensor as CandleTensor};
#[cfg(all(feature = "candle", feature = "model-bundles"))]
use candle_nn::{Linear as CandleLinear, Module as CandleModule, VarBuilder as CandleVarBuilder};
#[cfg(all(feature = "candle", feature = "model-bundles"))]
use candle_transformers::models::{bert as candle_bert, distilbert as candle_distilbert};
#[cfg(feature = "model-bundles")]
use model_runtime::ModelBundle;
use serde::{Deserialize, Serialize};
#[cfg(all(feature = "candle", feature = "model-bundles"))]
use serde_json::Value;
use text_core::{DetectError, Result};

use crate::model_tokenizer::{TokenizedText, TokenizerBundle};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
/// Text-oriented raw prediction shared by local and imported NLP runtimes.
pub struct RawPrediction {
    /// Raw prediction kind.
    pub kind: Option<String>,
    /// Label assigned by the model.
    pub label: Option<String>,
    /// Optional text span or document text.
    pub text: Option<String>,
    /// Confidence score.
    pub score: Option<f32>,
    #[serde(default)]
    /// Arbitrary runtime attributes, including offsets.
    pub attributes: BTreeMap<String, String>,
}

/// Sequence labeling backend, used for NER and token classification.
pub trait SequenceLabeler {
    /// Labels text.
    fn label_text(&mut self, text: &str) -> Result<Vec<RawPrediction>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(all(feature = "candle", feature = "model-bundles"))]
enum CandleTokenClassifierArchitecture {
    Bert,
    DistilBert,
}

/// Sequences per forward pass in [`CandleTokenClassifier::classify_batch`].
pub const TOKEN_CLASSIFIER_BATCH_SIZE: usize = 16;

#[derive(Clone)]
/// Candle token-classification session.
///
/// The weights are loaded once in [`CandleTokenClassifier::from_bundle`] and reused by every
/// call; clones share them. The session is `Send + Sync`.
pub struct CandleTokenClassifier {
    tokenizer: TokenizerBundle,
    labels: Vec<String>,
    /// Tokens the model takes per sequence; longer texts run as overlapping windows.
    #[cfg(all(feature = "candle", feature = "model-bundles"))]
    max_tokens: Option<usize>,
    #[cfg(all(feature = "candle", feature = "model-bundles"))]
    model: std::sync::Arc<CandleTokenClassifierModel>,
}

impl std::fmt::Debug for CandleTokenClassifier {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = formatter.debug_struct("CandleTokenClassifier");
        debug
            .field("tokenizer", &self.tokenizer)
            .field("labels", &self.labels);
        #[cfg(all(feature = "candle", feature = "model-bundles"))]
        debug
            .field("architecture", &self.model.architecture)
            .field("device", &self.model.device);
        debug.finish()
    }
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
enum CandleEncoder {
    Bert(candle_bert::BertModel),
    DistilBert(candle_distilbert::DistilBertModel),
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
struct CandleTokenClassifierModel {
    architecture: CandleTokenClassifierArchitecture,
    encoder: CandleEncoder,
    classifier: CandleLinear,
    device: CandleDevice,
}

impl CandleTokenClassifier {
    /// Loads the model from a bundle onto the default device (CUDA when this build and
    /// machine support it, otherwise the CPU).
    #[cfg(feature = "model-bundles")]
    pub fn from_bundle(bundle: ModelBundle) -> Result<Self> {
        #[cfg(all(feature = "candle", feature = "model-bundles"))]
        {
            let device = CandleDevice::cuda_if_available(0).unwrap_or(CandleDevice::Cpu);
            Self::from_bundle_on(bundle, device)
        }
        #[cfg(not(all(feature = "candle", feature = "model-bundles")))]
        {
            let _ = bundle;
            Err(invalid_argument(
                "native Candle token classification requires the `candle` feature",
            ))
        }
    }

    /// Loads the model from a bundle onto `device`.
    #[cfg(all(feature = "candle", feature = "model-bundles"))]
    pub fn from_bundle_on(bundle: ModelBundle, device: CandleDevice) -> Result<Self> {
        let config_path = required_bundle_file(&bundle, "config.json")?;
        let config = read_json(&config_path)?;
        let tokenizer = TokenizerBundle::from_bundle(&bundle)?;
        let model_paths = bundle_files_with_extension(&bundle, "safetensors");
        if model_paths.is_empty() {
            return Err(invalid_argument(
                "Candle token classification bundles must contain a `.safetensors` model file",
            ));
        }
        let architecture = token_classifier_architecture_from_config(&config)?;
        let model = load_candle_token_classifier(&config, &model_paths, architecture, device)?;
        Ok(Self {
            tokenizer,
            labels: labels_from_config(&config),
            max_tokens: model_max_tokens_from_config(&config),
            model: std::sync::Arc::new(model),
        })
    }

    /// Returns labels.
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// Returns tokenizer.
    pub fn tokenizer(&self) -> &TokenizerBundle {
        &self.tokenizer
    }

    /// Classifies text.
    pub fn classify(&self, text: &str) -> Result<Vec<RawPrediction>> {
        let tokens = self.tokenizer.tokenize(text)?;
        self.classify_tokenized(text, &tokens)
    }

    /// Classifies tokenized text.
    pub fn classify_tokenized(
        &self,
        text: &str,
        tokens: &TokenizedText,
    ) -> Result<Vec<RawPrediction>> {
        Ok(self
            .classify_tokenized_batch(&[(text, tokens)])?
            .pop()
            .unwrap_or_default())
    }

    /// Classifies several texts, padding up to [`TOKEN_CLASSIFIER_BATCH_SIZE`] of them into
    /// one forward pass. Returns one prediction list per text, in input order.
    pub fn classify_batch(&self, texts: &[&str]) -> Result<Vec<Vec<RawPrediction>>> {
        let tokens = texts
            .iter()
            .map(|text| self.tokenizer.tokenize(text))
            .collect::<Result<Vec<_>>>()?;
        let inputs = texts.iter().copied().zip(&tokens).collect::<Vec<_>>();
        self.classify_tokenized_batch(&inputs)
    }

    /// Classifies tokenized texts in padded batches; see [`Self::classify_batch`]. A text with
    /// more tokens than the model takes is labelled in overlapping windows.
    pub fn classify_tokenized_batch(
        &self,
        inputs: &[(&str, &TokenizedText)],
    ) -> Result<Vec<Vec<RawPrediction>>> {
        #[cfg(all(feature = "candle", feature = "model-bundles"))]
        {
            let mut windows = inputs
                .iter()
                .enumerate()
                .flat_map(|(index, (_, tokens))| token_windows(index, tokens, self.max_tokens))
                .collect::<Vec<_>>();
            // Batch sequences of similar length together to keep padding small.
            windows.sort_by_key(|window| window.tokens.input_ids.len());
            // Row-major logits `[tokens, labels]` of each whole text.
            let mut text_logits = vec![Vec::new(); inputs.len()];
            let mut label_count = 0;
            for chunk in windows.chunks(TOKEN_CLASSIFIER_BATCH_SIZE) {
                let batch = chunk
                    .iter()
                    .map(|window| window.tokens.as_ref())
                    .collect::<Vec<_>>();
                let (logits, sequence, labels) = self.model.forward(&batch)?;
                label_count = labels;
                for (row, window) in chunk.iter().enumerate() {
                    let target = &mut text_logits[window.input];
                    target.resize(inputs[window.input].1.input_ids.len() * labels, 0.0);
                    let from = (row * sequence + window.labelled.start) * labels;
                    let to = window.target * labels;
                    let count = window.labelled.len() * labels;
                    target[to..to + count].copy_from_slice(&logits[from..from + count]);
                }
            }
            inputs
                .iter()
                .zip(&text_logits)
                .map(|((text, tokens), logits)| {
                    token_predictions_from_logits(
                        text,
                        tokens,
                        logits,
                        &[tokens.input_ids.len(), label_count],
                        &self.labels,
                    )
                })
                .collect()
        }
        #[cfg(not(all(feature = "candle", feature = "model-bundles")))]
        {
            let _ = inputs;
            Err(invalid_argument(
                "native Candle token classification requires the `candle` feature",
            ))
        }
    }
}

impl SequenceLabeler for CandleTokenClassifier {
    fn label_text(&mut self, text: &str) -> Result<Vec<RawPrediction>> {
        self.classify(text)
    }
}

/// Tokens two neighbouring windows of a long text share. Each token is labelled by the window
/// that shows more of its surroundings.
#[cfg(all(feature = "candle", feature = "model-bundles"))]
const WINDOW_OVERLAP: usize = 128;

/// One model-sized row of a tokenized text.
#[cfg(all(feature = "candle", feature = "model-bundles"))]
struct TokenWindow<'a> {
    /// Index of the text in the caller's inputs.
    input: usize,
    tokens: std::borrow::Cow<'a, TokenizedText>,
    /// Positions in `tokens` this window labels.
    labelled: std::ops::Range<usize>,
    /// Position in the whole text's tokens of the first labelled token.
    target: usize,
}

/// Splits `tokens` into windows of at most `max_tokens`, each closed by the text's leading and
/// trailing special tokens (the ones without source offsets).
#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn token_windows(
    input: usize,
    tokens: &TokenizedText,
    max_tokens: Option<usize>,
) -> Vec<TokenWindow<'_>> {
    let total = tokens.input_ids.len();
    let max_tokens = max_tokens.unwrap_or(usize::MAX);
    if total <= max_tokens {
        return vec![TokenWindow {
            input,
            tokens: std::borrow::Cow::Borrowed(tokens),
            labelled: 0..total,
            target: 0,
        }];
    }
    let has_source =
        |offset: &Option<(usize, usize)>| offset.is_some_and(|(start, end)| start < end);
    let content_start = tokens.offsets.iter().position(has_source).unwrap_or(0);
    let content_end = tokens
        .offsets
        .iter()
        .rposition(has_source)
        .map_or(total, |last| last + 1);
    let special = content_start + (total - content_end);
    let room = max_tokens.saturating_sub(special).max(1);
    let overlap = WINDOW_OVERLAP.min(room / 2);

    let mut windows = Vec::new();
    let mut start = content_start;
    let mut target = content_start;
    loop {
        let end = (start + room).min(content_end);
        let labelled_end = if end == content_end {
            end
        } else {
            end - overlap / 2
        };
        let local = |position: usize| position - start + content_start;
        windows.push(TokenWindow {
            input,
            tokens: std::borrow::Cow::Owned(tokens.window(content_start, start..end, content_end)),
            labelled: local(target)..local(labelled_end),
            target,
        });
        if end == content_end {
            return windows;
        }
        target = labelled_end;
        start = end - overlap;
    }
}

/// Converts token-classification logits into token predictions.
pub fn token_predictions_from_logits(
    text: &str,
    tokens: &TokenizedText,
    logits: &[f32],
    shape: &[usize],
    labels: &[String],
) -> Result<Vec<RawPrediction>> {
    let (sequence, label_count) = match shape {
        [sequence, labels] => (*sequence, *labels),
        [batch, sequence, labels] if *batch == 1 => (*sequence, *labels),
        _ => {
            return Err(invalid_argument(format!(
                "unsupported token classification output shape `{shape:?}`"
            )));
        }
    };
    if label_count == 0 || logits.len() != sequence * label_count {
        return Err(invalid_argument(
            "token classification output shape does not match logits",
        ));
    }

    let mut predictions = Vec::new();
    for token_index in 0..sequence {
        if tokens.attention_mask.get(token_index).copied().unwrap_or(0) == 0 {
            continue;
        }
        let Some((start, end)) = tokens.offsets.get(token_index).copied().flatten() else {
            continue;
        };
        if start >= end || (!text.is_empty() && end > text.len()) {
            continue;
        }
        let offset = token_index * label_count;
        let scores = softmax(&logits[offset..offset + label_count]);
        let Some((label_index, score)) = scores
            .iter()
            .copied()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(&right.1))
        else {
            continue;
        };
        let label = labels
            .get(label_index)
            .cloned()
            .unwrap_or_else(|| format!("LABEL_{label_index}"));
        let mut prediction = RawPrediction {
            kind: Some("token".to_string()),
            label: Some(label),
            text: (end <= text.len()).then(|| text[start..end].to_string()),
            score: Some(score),
            ..RawPrediction::default()
        };
        prediction
            .attributes
            .insert("byte_start".to_string(), start.to_string());
        prediction
            .attributes
            .insert("byte_end".to_string(), end.to_string());
        prediction
            .attributes
            .insert("token_index".to_string(), token_index.to_string());
        predictions.push(prediction);
    }
    Ok(predictions)
}

/// Numerically stable softmax.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut values = logits
        .iter()
        .map(|value| (value - max).exp())
        .collect::<Vec<_>>();
    let total = values.iter().sum::<f32>();
    if total <= f32::EPSILON || !total.is_finite() {
        return vec![0.0; logits.len()];
    }
    for value in &mut values {
        *value /= total;
    }
    values
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn model_max_tokens_from_config(config: &Value) -> Option<usize> {
    config
        .get("max_position_embeddings")
        .or_else(|| config.get("max_seq_len"))
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn token_classifier_architecture_from_config(
    config: &Value,
) -> Result<CandleTokenClassifierArchitecture> {
    let architectures = architectures_from_config(config);
    if architectures.contains(&"DistilBertForTokenClassification") {
        return Ok(CandleTokenClassifierArchitecture::DistilBert);
    }
    if architectures.contains(&"BertForTokenClassification") {
        return Ok(CandleTokenClassifierArchitecture::Bert);
    }
    Err(invalid_argument(format!(
        "unsupported Candle token classification architecture {}; supported: DistilBertForTokenClassification, BertForTokenClassification",
        if architectures.is_empty() {
            "<missing>".to_string()
        } else {
            architectures.join(", ")
        },
    )))
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn architectures_from_config(config: &Value) -> Vec<&str> {
    config
        .get("architectures")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn required_bundle_file(bundle: &ModelBundle, remote_path: &str) -> Result<PathBuf> {
    bundle.file_path(remote_path).ok_or_else(|| {
        invalid_argument(format!(
            "model bundle `{}` is missing required file `{remote_path}`",
            bundle.manifest.name
        ))
    })
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn bundle_files_with_extension(bundle: &ModelBundle, extension: &str) -> Vec<PathBuf> {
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

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn read_json(path: &Path) -> Result<Value> {
    let data = std::fs::read(path)?;
    serde_json::from_slice(&data).map_err(|err| {
        DetectError::Source(format!("failed to parse JSON `{}`: {err}", path.display()))
    })
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn labels_from_config(config: &Value) -> Vec<String> {
    let Some(id2label) = config.get("id2label") else {
        return Vec::new();
    };
    if let Some(map) = id2label.as_object() {
        let mut labels = map
            .iter()
            .filter_map(|(key, value)| {
                Some((key.parse::<usize>().ok()?, value.as_str()?.to_string()))
            })
            .collect::<BTreeMap<_, _>>();
        if labels.is_empty() {
            return Vec::new();
        }
        let max = labels.keys().copied().max().unwrap_or(0);
        return (0..=max)
            .map(|index| {
                labels
                    .remove(&index)
                    .unwrap_or_else(|| format!("LABEL_{index}"))
            })
            .collect();
    }
    if let Some(values) = id2label.as_array() {
        return values
            .iter()
            .enumerate()
            .map(|(index, value)| {
                value
                    .as_str()
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("LABEL_{index}"))
            })
            .collect();
    }
    Vec::new()
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn load_candle_token_classifier(
    config: &Value,
    model_paths: &[PathBuf],
    architecture: CandleTokenClassifierArchitecture,
    device: CandleDevice,
) -> Result<CandleTokenClassifierModel> {
    let vb = candle_var_builder(model_paths, &device)?;
    let prefixes = model_prefix_candidates(config);
    let (encoder, used_prefix) = match architecture {
        CandleTokenClassifierArchitecture::Bert => {
            let config: candle_bert::Config =
                serde_json::from_value(config.clone()).map_err(|err| {
                    invalid_argument(format!("failed to parse BERT config for Candle: {err}"))
                })?;
            let (model, used_prefix) = load_candle_bert_model(&vb, &config, &prefixes)?;
            (CandleEncoder::Bert(model), used_prefix)
        }
        CandleTokenClassifierArchitecture::DistilBert => {
            let config: candle_distilbert::Config = serde_json::from_value(config.clone())
                .map_err(|err| {
                    invalid_argument(format!(
                        "failed to parse DistilBERT config for Candle: {err}"
                    ))
                })?;
            let (model, used_prefix) = load_candle_distilbert_model(&vb, &config, &prefixes)?;
            (CandleEncoder::DistilBert(model), used_prefix)
        }
    };
    let classifier_candidates = prioritized_layer_candidates(&used_prefix, "classifier");
    let classifier = load_required_candle_linear(&vb, &classifier_candidates, "classifier")?;
    Ok(CandleTokenClassifierModel {
        architecture,
        encoder,
        classifier,
        device,
    })
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
impl CandleTokenClassifierModel {
    /// Runs one padded batch; returns row-major logits `[batch, sequence, labels]` plus
    /// the padded sequence length and label count.
    fn forward(&self, batch: &[&TokenizedText]) -> Result<(Vec<f32>, usize, usize)> {
        let sequence = batch
            .iter()
            .map(|tokens| tokens.input_ids.len())
            .max()
            .unwrap_or(0);
        let device = &self.device;
        let input_ids = candle_input_ids(batch, sequence, device)?;
        let sequence_output = match &self.encoder {
            CandleEncoder::Bert(model) => {
                let token_type_ids = candle_token_type_ids(batch, sequence, device)?;
                let attention_mask = candle_attention_mask_keep(batch, sequence, device)?;
                model
                    .forward(&input_ids, &token_type_ids, Some(&attention_mask))
                    .map_err(candle_error)?
            }
            CandleEncoder::DistilBert(model) => {
                let attention_mask = candle_attention_mask_distil(batch, sequence, device)?;
                model
                    .forward(&input_ids, &attention_mask)
                    .map_err(candle_error)?
            }
        };
        let logits = self
            .classifier
            .forward(&sequence_output)
            .map_err(candle_error)?;
        let label_count = logits.dims().last().copied().unwrap_or(0);
        let values = logits
            .flatten_all()
            .map_err(candle_error)?
            .to_vec1::<f32>()
            .map_err(candle_error)?;
        Ok((values, sequence, label_count))
    }
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn candle_var_builder<'a>(
    model_paths: &'a [PathBuf],
    device: &CandleDevice,
) -> Result<CandleVarBuilder<'a>> {
    let paths = model_paths
        .iter()
        .map(|path| path.as_path())
        .collect::<Vec<_>>();
    unsafe { CandleVarBuilder::from_mmaped_safetensors(&paths, CandleDType::F32, device) }
        .map_err(candle_error)
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn load_candle_bert_model(
    vb: &CandleVarBuilder<'_>,
    config: &candle_bert::Config,
    prefixes: &[String],
) -> Result<(candle_bert::BertModel, String)> {
    let mut last_error = None;
    for prefix in prefixes {
        let model_vb = if prefix.is_empty() {
            vb.clone()
        } else {
            vb.pp(prefix)
        };
        match candle_bert::BertModel::load(model_vb, config) {
            Ok(model) => return Ok((model, prefix.clone())),
            Err(err) => last_error = Some(err.to_string()),
        }
    }
    Err(DetectError::Source(format!(
        "failed to load Candle BERT model for prefixes [{}]{}",
        prefixes.join(", "),
        last_error.map(|err| format!(": {err}")).unwrap_or_default()
    )))
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn load_candle_distilbert_model(
    vb: &CandleVarBuilder<'_>,
    config: &candle_distilbert::Config,
    prefixes: &[String],
) -> Result<(candle_distilbert::DistilBertModel, String)> {
    let mut last_error = None;
    for prefix in prefixes {
        let model_vb = if prefix.is_empty() {
            vb.clone()
        } else {
            vb.pp(prefix)
        };
        match candle_distilbert::DistilBertModel::load(model_vb, config) {
            Ok(model) => return Ok((model, prefix.clone())),
            Err(err) => last_error = Some(err.to_string()),
        }
    }
    Err(DetectError::Source(format!(
        "failed to load Candle DistilBERT model for prefixes [{}]{}",
        prefixes.join(", "),
        last_error.map(|err| format!(": {err}")).unwrap_or_default()
    )))
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn load_first_candle_linear(
    vb: &CandleVarBuilder<'_>,
    layer_paths: &[String],
) -> Result<Option<CandleLinear>> {
    for layer_path in layer_paths {
        if let Some(linear) = load_candle_linear(vb, layer_path)? {
            return Ok(Some(linear));
        }
    }
    Ok(None)
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn load_required_candle_linear(
    vb: &CandleVarBuilder<'_>,
    layer_paths: &[String],
    layer_name: &str,
) -> Result<CandleLinear> {
    load_first_candle_linear(vb, layer_paths)?.ok_or_else(|| {
        DetectError::Source(format!(
            "failed to load Candle `{layer_name}` layer from [{}]",
            layer_paths.join(", ")
        ))
    })
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn load_candle_linear(vb: &CandleVarBuilder<'_>, layer_path: &str) -> Result<Option<CandleLinear>> {
    let layer_vb = vb.pp(layer_path);
    if !layer_vb.contains_tensor("weight") {
        return Ok(None);
    }
    let weight = layer_vb.get_unchecked("weight").map_err(candle_error)?;
    let bias = if layer_vb.contains_tensor("bias") {
        Some(layer_vb.get_unchecked("bias").map_err(candle_error)?)
    } else {
        None
    };
    Ok(Some(CandleLinear::new(weight, bias)))
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn prioritized_layer_candidates(primary_prefix: &str, suffix: &str) -> Vec<String> {
    let mut candidates = Vec::new();
    if !primary_prefix.is_empty() {
        push_unique_string(&mut candidates, format!("{primary_prefix}.{suffix}"));
    }
    push_unique_string(&mut candidates, suffix.to_string());
    candidates
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn model_prefix_candidates(config: &Value) -> Vec<String> {
    let mut prefixes = Vec::new();
    push_unique_string(&mut prefixes, String::new());
    if let Some(model_type) = config.get("model_type").and_then(Value::as_str) {
        push_unique_string(&mut prefixes, model_type.to_string());
    }
    push_unique_string(&mut prefixes, "bert".to_string());
    push_unique_string(&mut prefixes, "distilbert".to_string());
    push_unique_string(&mut prefixes, "0.auto_model".to_string());
    push_unique_string(&mut prefixes, "auto_model".to_string());
    push_unique_string(&mut prefixes, "model".to_string());
    prefixes
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn push_unique_string(values: &mut Vec<String>, value: String) {
    if !values.iter().any(|existing| existing == &value) {
        values.push(value);
    }
}

/// Stacks one row per sequence into `[batch, sequence]`, padding each row with `pad`.
#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn padded_rows<T: Copy + candle_core::WithDType>(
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

#[cfg(all(feature = "candle", feature = "model-bundles"))]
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

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn candle_input_ids(
    batch: &[&TokenizedText],
    sequence: usize,
    device: &CandleDevice,
) -> Result<CandleTensor> {
    let values = padded_rows(batch, sequence, 0_u32, |tokens| {
        u32_ids(&tokens.input_ids, "input id")
    })?;
    CandleTensor::from_vec(values, (batch.len(), sequence), device).map_err(candle_error)
}

#[cfg(all(feature = "candle", feature = "model-bundles"))]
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
#[cfg(all(feature = "candle", feature = "model-bundles"))]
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
#[cfg(all(feature = "candle", feature = "model-bundles"))]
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

#[cfg(all(feature = "candle", feature = "model-bundles"))]
fn candle_error(error: candle_core::Error) -> DetectError {
    DetectError::Source(format!("Candle runtime error: {error}"))
}

fn invalid_argument(message: impl Into<String>) -> DetectError {
    DetectError::InvalidArgument(message.into())
}

#[cfg(all(test, feature = "candle", feature = "model-bundles"))]
mod tests {
    use super::*;

    /// `[CLS]`, `content` one-byte tokens with ids from 10, `[SEP]`.
    fn tokens(content: usize) -> TokenizedText {
        let ids = (0..content as i64).map(|index| index + 10);
        TokenizedText {
            input_ids: [1].into_iter().chain(ids).chain([2]).collect(),
            attention_mask: vec![1; content + 2],
            token_type_ids: Some(vec![0; content + 2]),
            offsets: [Some((0, 0))]
                .into_iter()
                .chain((0..content).map(|index| Some((index, index + 1))))
                .chain([Some((0, 0))])
                .collect(),
        }
    }

    #[test]
    fn windows_label_every_token_of_a_long_text_once() {
        for (content, max_tokens) in [(511, 512), (512, 512), (2_000, 512), (30, 8), (30, 3)] {
            let whole = tokens(content);
            let windows = token_windows(4, &whole, Some(max_tokens));
            assert!(windows.len() > 1, "{content} in {max_tokens}");
            let mut labelled = Vec::new();
            for window in &windows {
                let ids = &window.tokens.input_ids;
                assert!(ids.len() <= max_tokens);
                assert_eq!((ids[0], ids[ids.len() - 1], window.input), (1, 2, 4));
                assert_eq!(window.target, 1 + labelled.len());
                labelled.extend_from_slice(&ids[window.labelled.clone()]);
            }
            assert_eq!(labelled, whole.input_ids[1..=content]);
        }
    }

    #[test]
    fn a_fitting_text_is_one_whole_window() {
        let whole = tokens(6);
        let windows = token_windows(0, &whole, Some(8));
        assert_eq!(windows.len(), 1);
        assert_eq!(*windows[0].tokens, whole);
        assert_eq!((windows[0].labelled.clone(), windows[0].target), (0..8, 0));
    }
}

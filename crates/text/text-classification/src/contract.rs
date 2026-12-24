//! Backend-neutral requests and responses.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Text classification capability families exposed by this crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextClassificationTask {
    /// Single-text classification.
    TextClassification,
    /// Sentiment analysis.
    Sentiment,
    /// Zero-shot label classification.
    ZeroShotClassification,
}

impl TextClassificationTask {
    /// Returns all task variants.
    pub const ALL: &'static [Self] = &[
        Self::TextClassification,
        Self::Sentiment,
        Self::ZeroShotClassification,
    ];

    /// Returns the stable API path segment for this task.
    pub fn path_segment(self) -> &'static str {
        match self {
            Self::TextClassification => "classify",
            Self::Sentiment => "sentiment",
            Self::ZeroShotClassification => "zero-shot",
        }
    }
}

/// Runtime families for text classification execution and postprocessing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextClassificationRuntime {
    /// Candle-backed native inference.
    Candle,
    /// ONNX Runtime-backed native inference.
    Onnx,
    /// Browser-safe WASM postprocessing.
    WasmPostprocess,
    /// Caller-supplied model predictions.
    ImportedPredictions,
}

/// Behavior when the selected native model cannot run. There is no heuristic
/// fallback: the former `fast_fallback` and `lexical_fallback` policies (label-word
/// overlap and lexicon sentiment) were removed (#186).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FallbackPolicy {
    /// Return a typed error.
    #[default]
    Error,
}

/// Model selection supplied by API, CLI, or UI callers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ModelSelection {
    /// Optional preset or Hugging Face model identifier.
    #[serde(default)]
    pub model_id: Option<String>,
    /// Optional preferred runtime.
    #[serde(default)]
    pub runtime: Option<TextClassificationRuntime>,
    /// Fallback policy for unsupported native paths.
    #[serde(default)]
    pub fallback_policy: FallbackPolicy,
}

/// Imported prediction used by server, CLI, and WASM postprocessing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportedPrediction {
    /// Optional raw prediction kind.
    #[serde(default)]
    pub kind: Option<String>,
    /// Label emitted by the model.
    pub label: String,
    /// Optional text span or document text.
    #[serde(default)]
    pub text: Option<String>,
    /// Confidence score.
    pub score: f32,
    /// Arbitrary model attributes.
    #[serde(default)]
    pub attributes: BTreeMap<String, String>,
}

/// One label prediction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextClassPrediction {
    /// Label name.
    pub label: String,
    /// Confidence score.
    pub score: f32,
}

/// Request for single-text classification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextClassificationRequest {
    /// Input text.
    pub text: String,
    /// Optional fixed label set.
    #[serde(default)]
    pub labels: Vec<String>,
    /// Maximum prediction count.
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    /// Whether labels are independent.
    #[serde(default)]
    pub multi_label: bool,
    /// Model selection.
    #[serde(default)]
    pub model: ModelSelection,
    /// Caller-supplied model predictions.
    #[serde(default)]
    pub imported_predictions: Vec<ImportedPrediction>,
}

/// Response for single-text classification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextClassificationResponse {
    /// Accepted flag for generated package surfaces.
    pub accepted: bool,
    /// Operation name.
    pub operation: String,
    /// Input text.
    pub text: String,
    /// Selected model id.
    pub model_id: String,
    /// Runtime used.
    pub runtime: TextClassificationRuntime,
    /// Ranked label predictions.
    pub predictions: Vec<TextClassPrediction>,
}

/// Request for sentiment analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SentimentRequest {
    /// Input text.
    pub text: String,
    /// Model selection.
    #[serde(default)]
    pub model: ModelSelection,
    /// Caller-supplied model predictions.
    #[serde(default)]
    pub imported_predictions: Vec<ImportedPrediction>,
}

/// Response for sentiment analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SentimentResponse {
    /// Accepted flag for generated package surfaces.
    pub accepted: bool,
    /// Operation name.
    pub operation: String,
    /// Input text.
    pub text: String,
    /// Selected model id.
    pub model_id: String,
    /// Runtime used.
    pub runtime: TextClassificationRuntime,
    /// Winning label.
    pub label: String,
    /// Positive score.
    pub positive_score: f32,
    /// Negative score.
    pub negative_score: f32,
    /// Compound score.
    pub compound: f32,
    /// Ranked predictions.
    pub predictions: Vec<TextClassPrediction>,
}

/// Request for zero-shot classification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ZeroShotClassificationRequest {
    /// Input text.
    pub text: String,
    /// Candidate labels.
    pub labels: Vec<String>,
    /// Hypothesis template.
    #[serde(default = "default_hypothesis_template")]
    pub hypothesis_template: String,
    /// Model selection.
    #[serde(default)]
    pub model: ModelSelection,
    /// Caller-supplied model predictions.
    #[serde(default)]
    pub imported_predictions: Vec<ImportedPrediction>,
}

/// Response for zero-shot classification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ZeroShotClassificationResponse {
    /// Accepted flag for generated package surfaces.
    pub accepted: bool,
    /// Operation name.
    pub operation: String,
    /// Input text.
    pub text: String,
    /// Selected model id.
    pub model_id: String,
    /// Runtime used.
    pub runtime: TextClassificationRuntime,
    /// Ranked labels.
    pub predictions: Vec<TextClassPrediction>,
    /// Constructed hypotheses.
    pub hypotheses: Vec<String>,
}

fn default_top_k() -> usize {
    3
}

fn default_hypothesis_template() -> String {
    "This example is about {}.".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_carry_no_model_execution_policy() {
        let value = serde_json::to_value(TextClassificationRequest {
            text: "rust is reliable".to_string(),
            labels: vec!["positive".to_string(), "negative".to_string()],
            top_k: 2,
            multi_label: false,
            model: ModelSelection {
                model_id: Some("distilbert-sst2".to_string()),
                ..ModelSelection::default()
            },
            imported_predictions: Vec::new(),
        })
        .unwrap();
        assert_eq!(value["model"]["modelId"], "distilbert-sst2");
        let keys = value.as_object().unwrap().keys().collect::<Vec<_>>();
        for policy in [
            "localModel",
            "autoDownload",
            "hfToken",
            "cacheDir",
            "maxRetries",
        ] {
            assert!(
                !keys.iter().any(|key| *key == policy),
                "{policy} in {keys:?}"
            );
        }
    }
}

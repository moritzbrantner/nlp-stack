//! Backend-neutral requests and responses for a question over supplied context.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Runtime families for extractive question answering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuestionAnsweringRuntime {
    /// Candle-backed native inference.
    Candle,
    /// ONNX Runtime-backed native inference.
    Onnx,
    /// Browser-safe WASM postprocessing.
    WasmPostprocess,
    /// No QA model ran because retrieval found nothing to answer from; the response
    /// has no answers. Serialized `not_run`.
    NotRun,
    /// Caller-supplied model predictions.
    ImportedPredictions,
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
    pub runtime: Option<QuestionAnsweringRuntime>,
}

/// Behavior when local QA cannot run. There is no heuristic answer fallback: the
/// former `heuristicIfUnavailable` policy was removed (#186).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum QuestionAnsweringFallbackPolicy {
    /// Return a typed error.
    #[default]
    Error,
}

/// Text span used by QA responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextSpanRef {
    /// Byte start offset.
    pub byte_start: usize,
    /// Byte end offset.
    pub byte_end: usize,
    /// Character start offset.
    pub char_start: usize,
    /// Character end offset.
    pub char_end: usize,
}

/// Imported span prediction used by server, CLI, and WASM postprocessing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportedAnswerPrediction {
    /// Optional raw prediction kind.
    #[serde(default)]
    pub kind: Option<String>,
    /// Label emitted by the model.
    #[serde(default)]
    pub label: Option<String>,
    /// Answer text or span text.
    #[serde(default)]
    pub text: Option<String>,
    /// Confidence score.
    pub score: f32,
    /// Arbitrary model attributes, including offsets.
    #[serde(default)]
    pub attributes: BTreeMap<String, String>,
}

/// Request for extractive question answering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QuestionAnsweringRequest {
    /// Question text.
    pub question: String,
    /// Context text.
    pub context: String,
    /// Maximum answer count.
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    /// Model selection.
    #[serde(default)]
    pub model: ModelSelection,
    /// Imported span predictions.
    #[serde(default)]
    pub imported_predictions: Vec<ImportedAnswerPrediction>,
    /// Fallback policy when native execution is unavailable.
    #[serde(default)]
    pub fallback_policy: Option<QuestionAnsweringFallbackPolicy>,
}

/// One QA answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AnswerPrediction {
    /// Answer text.
    pub answer: String,
    /// Confidence score.
    pub score: f32,
    /// Optional context span.
    pub span: Option<TextSpanRef>,
}

/// Response for extractive question answering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QuestionAnsweringResponse {
    /// Accepted flag for generated package surfaces.
    pub accepted: bool,
    /// Operation name.
    pub operation: String,
    /// Question text.
    pub question: String,
    /// Selected model id.
    pub model_id: String,
    /// Runtime used.
    pub runtime: QuestionAnsweringRuntime,
    /// Candidate answers.
    pub answers: Vec<AnswerPrediction>,
}

/// Request for running multiple imported-span QA requests in one call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QuestionAnsweringBatchRequest {
    /// Question-answering requests to run.
    pub requests: Vec<QuestionAnsweringRequest>,
}

/// One item result from a batch QA run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QuestionAnsweringBatchItem {
    /// Zero-based request index.
    pub index: usize,
    /// Whether the item succeeded.
    pub accepted: bool,
    /// Successful item response.
    #[serde(default)]
    pub response: Option<QuestionAnsweringResponse>,
    /// Item-level error message.
    #[serde(default)]
    pub error: Option<String>,
}

/// Response for a batch QA run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QuestionAnsweringBatchResponse {
    /// Accepted flag for generated package surfaces.
    pub accepted: bool,
    /// Operation name.
    pub operation: String,
    /// Successful item count.
    pub successes: usize,
    /// Failed item count.
    pub failures: usize,
    /// Per-item results in request order.
    pub results: Vec<QuestionAnsweringBatchItem>,
}

/// Backward-compatible alias for the batch item DTO.
pub type QuestionAnsweringBatchItemResult = QuestionAnsweringBatchItem;

pub(crate) fn default_top_k() -> usize {
    3
}

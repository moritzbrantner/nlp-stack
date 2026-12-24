//! Registered models and the task schema.

use serde::{Deserialize, Serialize};

use crate::QuestionAnsweringRuntime;

/// Model metadata for UI and CLI discovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QuestionAnsweringModelMetadata {
    /// Stable local preset id.
    pub id: String,
    /// Upstream model id or strategy id.
    pub model_id: String,
    /// Preferred runtime.
    pub runtime: QuestionAnsweringRuntime,
    /// Whether the runtime is available in the default contributor build.
    pub supported: bool,
    /// Whether this entry has an implemented native load/run path.
    pub loadable: bool,
    /// Optional fallback preset id.
    pub fallback: Option<String>,
    /// Cargo feature required for native loading.
    pub required_feature: Option<String>,
    /// Setup command or note required before loading.
    pub required_setup: Option<String>,
    /// Surface operation that smokes the implemented path.
    pub smoke_operation: Option<String>,
    /// Human-readable note for unsupported or fallback-only paths.
    pub note: Option<String>,
}

/// Returns the question-answering model catalog.
pub fn model_catalog() -> Vec<QuestionAnsweringModelMetadata> {
    vec![QuestionAnsweringModelMetadata {
        id: "roberta-base-squad2-onnx".to_string(),
        model_id: "onnx-community/roberta-base-squad2-ONNX".to_string(),
        runtime: QuestionAnsweringRuntime::Onnx,
        supported: cfg!(feature = "local-onnx"),
        loadable: cfg!(feature = "local-onnx"),
        fallback: None,
        required_feature: Some("local-onnx".to_string()),
        required_setup: Some("First run downloads the ONNX bundle into .model-runtime".to_string()),
        smoke_operation: Some("qa.answer".to_string()),
        note: Some("Local ONNX extractive QA default when built with local-onnx.".to_string()),
    }]
}

/// Returns preset ids registered for question answering.
pub fn registered_question_answering_presets() -> Vec<String> {
    model_catalog().into_iter().map(|model| model.id).collect()
}

/// Returns a JSON value for the question-answering schema catalog.
pub fn schema_summary() -> serde_json::Value {
    serde_json::json!({
        "task": "question_answering",
        "path": "/api/question-answer",
        "models": model_catalog(),
        "registeredPresets": registered_question_answering_presets(),
    })
}

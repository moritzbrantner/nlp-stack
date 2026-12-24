//! Registered models and the task schema.

use serde::{Deserialize, Serialize};

use crate::{TextClassificationRuntime, TextClassificationTask};

/// Default model for classification and sentiment.
pub(crate) const DEFAULT_SEQUENCE_MODEL: &str = "distilbert-sst2";
/// Default model for zero-shot classification.
pub(crate) const DEFAULT_ZERO_SHOT_MODEL: &str = "xenova-bart-large-mnli-onnx";

/// Model metadata for UI and CLI discovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextClassificationModelMetadata {
    /// Stable local preset id.
    pub id: String,
    /// Upstream model id or strategy id.
    pub model_id: String,
    /// Task family.
    pub task: TextClassificationTask,
    /// Preferred runtime.
    pub runtime: TextClassificationRuntime,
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

/// Returns the model catalog, optionally filtered by classification task.
pub fn model_catalog(task: Option<TextClassificationTask>) -> Vec<TextClassificationModelMetadata> {
    let models = vec![
        metadata(
            DEFAULT_SEQUENCE_MODEL,
            "distilbert-base-uncased-finetuned-sst-2-english",
            TextClassificationTask::TextClassification,
            TextClassificationRuntime::Candle,
            cfg!(all(feature = "candle", feature = "model-bundles")),
            None,
            Some("Local Candle default for text classification when built with local-models."),
        ),
        metadata(
            DEFAULT_SEQUENCE_MODEL,
            "distilbert-base-uncased-finetuned-sst-2-english",
            TextClassificationTask::Sentiment,
            TextClassificationRuntime::Candle,
            cfg!(all(feature = "candle", feature = "model-bundles")),
            None,
            Some("Local Candle default for sentiment when built with local-models."),
        ),
        metadata(
            DEFAULT_ZERO_SHOT_MODEL,
            "Xenova/bart-large-mnli",
            TextClassificationTask::ZeroShotClassification,
            TextClassificationRuntime::Onnx,
            cfg!(all(feature = "onnx", feature = "model-bundles")),
            None,
            Some("Local ONNX pair/NLI default for zero-shot classification when built with local-models."),
        ),
    ];

    models
        .into_iter()
        .filter(|model| task.map(|task| task == model.task).unwrap_or(true))
        .collect()
}

/// Returns preset ids registered for text classification capabilities.
pub fn registered_text_classification_presets() -> Vec<String> {
    model_catalog(None)
        .into_iter()
        .map(|model| model.id)
        .collect()
}

fn metadata(
    id: &str,
    model_id: &str,
    task: TextClassificationTask,
    runtime: TextClassificationRuntime,
    supported: bool,
    fallback: Option<&str>,
    note: Option<&str>,
) -> TextClassificationModelMetadata {
    TextClassificationModelMetadata {
        id: id.to_string(),
        model_id: model_id.to_string(),
        task,
        runtime,
        supported,
        loadable: supported,
        fallback: fallback.map(str::to_string),
        required_feature: match runtime {
            TextClassificationRuntime::Candle => Some("local-models".to_string()),
            TextClassificationRuntime::Onnx => Some("local-models".to_string()),
            _ => None,
        },
        required_setup: Some("First run may download the model bundle into .model-runtime when the execution context's bundle policy allows auto_download.".to_string()),
        smoke_operation: Some(match task {
            TextClassificationTask::TextClassification => "classification.classify".to_string(),
            TextClassificationTask::Sentiment => "classification.sentiment".to_string(),
            TextClassificationTask::ZeroShotClassification => "classification.zeroShot".to_string(),
        }),
        note: note.map(str::to_string),
    }
}

/// Parses a task name from API path or CLI input.
pub fn parse_task(value: &str) -> Option<TextClassificationTask> {
    TextClassificationTask::ALL.iter().copied().find(|task| {
        task.path_segment() == value || format!("{task:?}").eq_ignore_ascii_case(value)
    })
}

/// Returns a JSON value for the text classification schema catalog.
pub fn schema_summary() -> serde_json::Value {
    serde_json::json!({
        "tasks": TextClassificationTask::ALL.iter().map(|task| serde_json::json!({
            "task": task,
            "path": format!("/api/{}", task.path_segment())
        })).collect::<Vec<_>>(),
        "models": model_catalog(None),
        "registeredPresets": registered_text_classification_presets(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_is_classification_only() {
        let tasks = model_catalog(None)
            .into_iter()
            .map(|model| model.task)
            .collect::<std::collections::BTreeSet<_>>();
        assert!(tasks.contains(&TextClassificationTask::TextClassification));
        assert!(tasks.contains(&TextClassificationTask::Sentiment));
        assert!(tasks.contains(&TextClassificationTask::ZeroShotClassification));
    }

    #[test]
    fn catalog_marks_local_models_by_feature() {
        let classify = model_catalog(Some(TextClassificationTask::TextClassification))
            .into_iter()
            .find(|model| model.id == "distilbert-sst2")
            .expect("distilbert catalog entry");
        assert_eq!(
            classify.loadable,
            cfg!(all(feature = "candle", feature = "model-bundles"))
        );
        assert_eq!(classify.required_feature.as_deref(), Some("local-models"));
    }
}

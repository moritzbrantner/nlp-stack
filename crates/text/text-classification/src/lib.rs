#![doc = include_str!("../README.md")]

mod catalog;
mod contract;
mod execution;
mod local;
mod models;
pub mod nli;
mod predictions;
pub mod surface;
#[cfg(any(feature = "candle", feature = "onnx"))]
mod tokenizer;

pub use catalog::{
    model_catalog, parse_task, registered_text_classification_presets, schema_summary,
    TextClassificationModelMetadata,
};
pub use contract::{
    FallbackPolicy, ImportedPrediction, ModelSelection, SentimentRequest, SentimentResponse,
    TextClassPrediction, TextClassificationRequest, TextClassificationResponse,
    TextClassificationRuntime, TextClassificationTask, ZeroShotClassificationRequest,
    ZeroShotClassificationResponse,
};
pub use execution::{
    analyze_sentiment, analyze_sentiment_with_context, classify_text, classify_text_with_context,
    zero_shot_classify, zero_shot_classify_with_context, TextClassificationExecutionContext,
};
/// Foundation bundle policy consumed by [`TextClassificationExecutionContext`].
#[cfg(feature = "model-bundles")]
pub use model_runtime::ModelBundleResolveOptions;
#[cfg(feature = "onnx")]
pub use models::OnnxZeroShotClassifier;
#[cfg(feature = "candle")]
pub use models::{CandleSequenceClassifier, SEQUENCE_CLASSIFIER_BATCH_SIZE};
pub use models::{PairSequenceClassifier, RawPrediction, SequenceClassifier};
#[cfg(feature = "onnx")]
pub use nli::{load_nli_preset, NliPresetLoadOptions, OnnxNliClassifier};
pub use nli::{NliLabel, NliPrediction, NliPreset, NliPresetFile};

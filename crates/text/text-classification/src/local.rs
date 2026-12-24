//! Local model bundles: resolution, the per-process session cache, and the tasks that
//! run on them.

#[cfg(any(feature = "candle", feature = "onnx"))]
use std::path::PathBuf;

use text_core::{DetectError, Result};

#[cfg(feature = "onnx")]
use crate::predictions::normalize_prediction_scores;
#[cfg(feature = "candle")]
use crate::predictions::{class_predictions_from_raw, score_for_label};
#[cfg(any(feature = "candle", feature = "onnx"))]
use crate::TextClassificationRuntime;
#[cfg(feature = "candle")]
use crate::{CandleSequenceClassifier, SequenceClassifier};
#[cfg(feature = "onnx")]
use crate::{OnnxZeroShotClassifier, PairSequenceClassifier, TextClassPrediction};
use crate::{
    SentimentRequest, SentimentResponse, TextClassificationExecutionContext,
    TextClassificationRequest, TextClassificationResponse, ZeroShotClassificationRequest,
    ZeroShotClassificationResponse,
};

pub(crate) fn run_local_classification(
    request: &TextClassificationRequest,
    context: &TextClassificationExecutionContext<'_>,
) -> Result<TextClassificationResponse> {
    #[cfg(feature = "candle")]
    {
        let model_id = local_model_id(request.model.model_id.as_deref(), "distilbert-sst2");
        let mut classifier = local_sequence_classifier(
            &local_bundle_options(context),
            &model_id,
            model_runtime::ModelPreset::DistilbertSst2,
        )?;
        let predictions = class_predictions_from_raw(
            classifier.classify_text(&request.text, &request.labels)?,
            request.top_k,
        );
        Ok(TextClassificationResponse {
            accepted: true,
            operation: "classify".to_string(),
            text: request.text.clone(),
            model_id,
            runtime: TextClassificationRuntime::Candle,
            predictions,
        })
    }
    #[cfg(not(feature = "candle"))]
    {
        let _ = (request, context);
        unsupported_runtime("local text classification requires the `local-models` feature")
    }
}

pub(crate) fn run_local_sentiment(
    request: &SentimentRequest,
    context: &TextClassificationExecutionContext<'_>,
) -> Result<SentimentResponse> {
    #[cfg(feature = "candle")]
    {
        let model_id = local_model_id(request.model.model_id.as_deref(), "distilbert-sst2");
        let mut classifier = local_sequence_classifier(
            &local_bundle_options(context),
            &model_id,
            model_runtime::ModelPreset::DistilbertSst2,
        )?;
        let labels = ["negative", "positive"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();
        let predictions =
            class_predictions_from_raw(classifier.classify_text(&request.text, &labels)?, 2);
        let label = predictions
            .first()
            .map(|prediction| prediction.label.clone())
            .unwrap_or_else(|| "neutral".to_string());
        let positive_score = score_for_label(&predictions, &["positive", "label_1"]);
        let negative_score = score_for_label(&predictions, &["negative", "label_0"]);
        Ok(SentimentResponse {
            accepted: true,
            operation: "sentiment".to_string(),
            text: request.text.clone(),
            model_id,
            runtime: TextClassificationRuntime::Candle,
            label,
            positive_score,
            negative_score,
            compound: positive_score - negative_score,
            predictions,
        })
    }
    #[cfg(not(feature = "candle"))]
    {
        let _ = (request, context);
        unsupported_runtime("local sentiment requires the `local-models` feature")
    }
}

pub(crate) fn run_local_zero_shot(
    request: &ZeroShotClassificationRequest,
    hypotheses: Vec<String>,
    context: &TextClassificationExecutionContext<'_>,
) -> Result<ZeroShotClassificationResponse> {
    #[cfg(feature = "onnx")]
    {
        let model_id = local_model_id(
            request.model.model_id.as_deref(),
            "xenova-bart-large-mnli-onnx",
        );
        let classifier = local_zero_shot_classifier(&local_bundle_options(context), &model_id)?;
        let raw = classifier
            .lock()
            .map_err(|_| DetectError::Source("zero-shot classifier lock poisoned".to_string()))?
            .classify_pairs(&request.text, &hypotheses)?;
        let mut predictions = raw
            .into_iter()
            .enumerate()
            .filter_map(|(index, prediction)| {
                Some(TextClassPrediction {
                    label: request.labels.get(index)?.clone(),
                    score: prediction.score.unwrap_or(0.0),
                })
            })
            .collect::<Vec<_>>();
        predictions.sort_by(|left, right| right.score.total_cmp(&left.score));
        normalize_prediction_scores(&mut predictions);
        Ok(ZeroShotClassificationResponse {
            accepted: true,
            operation: "zero-shot".to_string(),
            text: request.text.clone(),
            model_id,
            runtime: TextClassificationRuntime::Onnx,
            predictions,
            hypotheses,
        })
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (request, hypotheses, context);
        unsupported_runtime("local zero-shot classification requires the `local-models` feature")
    }
}

#[cfg(any(feature = "candle", feature = "onnx"))]
fn local_model_id(selected_model_id: Option<&str>, default_model_id: &str) -> String {
    selected_model_id.unwrap_or(default_model_id).to_string()
}

/// Loaded sequence classifiers keyed by bundle root and model id (default device); clones
/// share the weights, so each model is read from disk once per process.
#[cfg(feature = "candle")]
fn local_sequence_classifier(
    options: &model_runtime::ModelBundleResolveOptions,
    model_id: &str,
    default_preset: model_runtime::ModelPreset,
) -> Result<CandleSequenceClassifier> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    type Cache = Mutex<HashMap<(PathBuf, String), CandleSequenceClassifier>>;
    static CLASSIFIERS: OnceLock<Cache> = OnceLock::new();
    let key = (options.bundle_root.clone(), model_id.to_string());
    let cache = CLASSIFIERS.get_or_init(Default::default);
    if let Some(classifier) = cache.lock().ok().and_then(|cache| cache.get(&key).cloned()) {
        return Ok(classifier);
    }
    let classifier = CandleSequenceClassifier::from_bundle(resolve_local_bundle(
        options,
        model_id,
        default_preset,
    )?)?;
    if let Ok(mut cache) = cache.lock() {
        cache.insert(key, classifier.clone());
    }
    Ok(classifier)
}

/// Loaded ONNX zero-shot classifiers keyed by bundle root and model id; each model and
/// tokenizer is read from disk once per process. The ONNX session needs `&mut`, so callers
/// take the lock.
#[cfg(feature = "onnx")]
fn local_zero_shot_classifier(
    options: &model_runtime::ModelBundleResolveOptions,
    model_id: &str,
) -> Result<std::sync::Arc<std::sync::Mutex<OnnxZeroShotClassifier>>> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    type Cache = Mutex<HashMap<(PathBuf, String), Arc<Mutex<OnnxZeroShotClassifier>>>>;
    static CLASSIFIERS: OnceLock<Cache> = OnceLock::new();
    let key = (options.bundle_root.clone(), model_id.to_string());
    let cache = CLASSIFIERS.get_or_init(Default::default);
    if let Some(classifier) = cache.lock().ok().and_then(|cache| cache.get(&key).cloned()) {
        return Ok(classifier);
    }
    let classifier = Arc::new(Mutex::new(OnnxZeroShotClassifier::from_bundle(
        resolve_local_bundle(
            options,
            model_id,
            model_runtime::ModelPreset::XenovaBartLargeMnliOnnx,
        )?,
    )?));
    if let Ok(mut cache) = cache.lock() {
        cache.insert(key, classifier.clone());
    }
    Ok(classifier)
}

#[cfg(any(feature = "candle", feature = "onnx"))]
fn resolve_local_bundle(
    options: &model_runtime::ModelBundleResolveOptions,
    model_id: &str,
    default_preset: model_runtime::ModelPreset,
) -> Result<model_runtime::ModelBundle> {
    use model_runtime::{resolve_or_download_bundle, ModelPreset};

    let preset = model_id.parse::<ModelPreset>().unwrap_or(default_preset);
    resolve_or_download_bundle(&preset.spec(), options)
        .map_err(|error| DetectError::Source(error.to_string()))
}

/// The bundle policy for a local run; `runs_local_models` guarantees it is set.
#[cfg(any(feature = "candle", feature = "onnx"))]
fn local_bundle_options(
    context: &TextClassificationExecutionContext<'_>,
) -> model_runtime::ModelBundleResolveOptions {
    context.local_models.clone().unwrap_or_default()
}

#[cfg(any(not(feature = "candle"), not(feature = "onnx")))]
fn unsupported_runtime<T>(message: &str) -> Result<T> {
    Err(DetectError::InvalidArgument(format!(
        "unsupported_runtime: {message}"
    )))
}

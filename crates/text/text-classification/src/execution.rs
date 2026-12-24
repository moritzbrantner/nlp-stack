//! Runs the classification tasks: imported predictions first, then a caller-supplied
//! backend, then a local model. Without any of them a task fails.

use text_core::{DetectError, Result};

use crate::catalog::{DEFAULT_SEQUENCE_MODEL, DEFAULT_ZERO_SHOT_MODEL};
use crate::local::{run_local_classification, run_local_sentiment, run_local_zero_shot};
use crate::predictions::{
    class_predictions_from_raw, normalize_predictions, sentiment_response, zero_shot_predictions,
    SentimentLabels,
};
use crate::{
    ModelSelection, PairSequenceClassifier, SentimentRequest, SentimentResponse,
    SequenceClassifier, TextClassificationRequest, TextClassificationResponse,
    TextClassificationRuntime, ZeroShotClassificationRequest, ZeroShotClassificationResponse,
};

/// Execution configuration for classification: caller-supplied backends and the local
/// model bundle policy. Requests stay backend-neutral; where a model comes from (bundle
/// root, downloads, cache, credentials, retries) is configured here, not in the request.
///
/// Build it with `..Default::default()` so the feature-gated `local_models` field does
/// not break struct literals when another crate enables `model-bundles`.
#[derive(Default)]
pub struct TextClassificationExecutionContext<'a> {
    /// Optional text classifier.
    pub classifier: Option<&'a mut dyn SequenceClassifier>,
    /// Optional zero-shot/pair classifier.
    pub pair_classifier: Option<&'a mut dyn PairSequenceClassifier>,
    /// When set, runs the local model selected by [`ModelSelection::model_id`] (default
    /// `distilbert-sst2`, or `xenova-bart-large-mnli-onnx` for zero-shot) resolved with
    /// this foundation bundle policy if no backend or imported predictions are supplied.
    #[cfg(feature = "model-bundles")]
    pub local_models: Option<model_runtime::ModelBundleResolveOptions>,
}

impl<'a> TextClassificationExecutionContext<'a> {
    /// Context that classifies with `classifier`.
    pub fn with_classifier(classifier: &'a mut dyn SequenceClassifier) -> Self {
        Self {
            classifier: Some(classifier),
            ..Self::default()
        }
    }

    /// Context that runs zero-shot classification with `pair_classifier`.
    pub fn with_pair_classifier(pair_classifier: &'a mut dyn PairSequenceClassifier) -> Self {
        Self {
            pair_classifier: Some(pair_classifier),
            ..Self::default()
        }
    }

    /// Context that runs local models resolved with `options`.
    #[cfg(feature = "model-bundles")]
    pub fn with_local_models(options: model_runtime::ModelBundleResolveOptions) -> Self {
        Self {
            local_models: Some(options),
            ..Self::default()
        }
    }

    fn runs_local_models(&self) -> bool {
        #[cfg(feature = "model-bundles")]
        {
            self.local_models.is_some()
        }
        #[cfg(not(feature = "model-bundles"))]
        {
            false
        }
    }
}

/// Runs classification with an optional classifier backend.
pub fn classify_text_with_context(
    request: TextClassificationRequest,
    context: &mut TextClassificationExecutionContext<'_>,
) -> Result<TextClassificationResponse> {
    ensure_non_empty(&request.text, "text")?;
    if !request.imported_predictions.is_empty() {
        return classify_text(request);
    }
    let model_id = selected_model(&request.model, DEFAULT_SEQUENCE_MODEL);
    if let Some(classifier) = context.classifier.as_deref_mut() {
        let runtime = classifier.runtime();
        let raw = classifier.classify_text(&request.text, &request.labels)?;
        return Ok(TextClassificationResponse {
            accepted: true,
            operation: "classify".to_string(),
            text: request.text,
            model_id,
            runtime,
            predictions: class_predictions_from_raw(raw, request.top_k),
        });
    }
    if context.runs_local_models() {
        return run_local_classification(&request, context);
    }
    missing_model(
        "classification requires a classifier backend, a local model or imported predictions",
    )
}

/// Runs sentiment with an optional classifier backend.
pub fn analyze_sentiment_with_context(
    request: SentimentRequest,
    context: &mut TextClassificationExecutionContext<'_>,
) -> Result<SentimentResponse> {
    ensure_non_empty(&request.text, "text")?;
    if !request.imported_predictions.is_empty() {
        return analyze_sentiment(request);
    }
    let model_id = selected_model(&request.model, DEFAULT_SEQUENCE_MODEL);
    if let Some(classifier) = context.classifier.as_deref_mut() {
        let labels = ["negative", "neutral", "positive"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();
        let runtime = classifier.runtime();
        let predictions = class_predictions_from_raw(
            classifier.classify_text(&request.text, &labels)?,
            labels.len(),
        );
        return Ok(sentiment_response(
            request.text,
            model_id,
            runtime,
            predictions,
            SentimentLabels::THREE_CLASS,
        ));
    }
    if context.runs_local_models() {
        return run_local_sentiment(&request, context);
    }
    missing_model("sentiment requires a classifier backend, a local model or imported predictions")
}

/// Runs zero-shot classification with an optional classifier backend.
pub fn zero_shot_classify_with_context(
    request: ZeroShotClassificationRequest,
    context: &mut TextClassificationExecutionContext<'_>,
) -> Result<ZeroShotClassificationResponse> {
    ensure_non_empty(&request.text, "text")?;
    if request.labels.is_empty() {
        return Err(DetectError::InvalidArgument(
            "zero-shot request must include at least one label".to_string(),
        ));
    }
    if !request.imported_predictions.is_empty() {
        return zero_shot_classify(request);
    }
    let model_id = selected_model(&request.model, DEFAULT_ZERO_SHOT_MODEL);
    let hypotheses = hypotheses(&request);
    if let Some(pair_classifier) = context.pair_classifier.as_deref_mut() {
        let runtime = pair_classifier.runtime();
        let predictions = zero_shot_predictions(
            pair_classifier.classify_pairs(&request.text, &hypotheses)?,
            &request.labels,
        );
        return Ok(ZeroShotClassificationResponse {
            accepted: true,
            operation: "zero-shot".to_string(),
            text: request.text,
            model_id,
            runtime,
            predictions,
            hypotheses,
        });
    }
    if context.runs_local_models() {
        return run_local_zero_shot(&request, hypotheses, context);
    }
    missing_model("zero-shot classification requires a classifier backend, a local model or imported predictions")
}

/// Runs classification from imported predictions. Local models and backends run through
/// [`classify_text_with_context`].
pub fn classify_text(request: TextClassificationRequest) -> Result<TextClassificationResponse> {
    ensure_non_empty(&request.text, "text")?;
    let model_id = selected_model(&request.model, DEFAULT_SEQUENCE_MODEL);

    if !request.imported_predictions.is_empty() {
        return Ok(TextClassificationResponse {
            accepted: true,
            operation: "classify".to_string(),
            text: request.text,
            model_id,
            runtime: TextClassificationRuntime::ImportedPredictions,
            predictions: normalize_predictions(request.imported_predictions, request.top_k),
        });
    }

    missing_model("text classification requires a local model or imported predictions")
}

/// Runs sentiment from imported predictions. Local models and backends run through
/// [`analyze_sentiment_with_context`].
pub fn analyze_sentiment(request: SentimentRequest) -> Result<SentimentResponse> {
    ensure_non_empty(&request.text, "text")?;
    let model_id = selected_model(&request.model, DEFAULT_SEQUENCE_MODEL);

    if !request.imported_predictions.is_empty() {
        let predictions = normalize_predictions(request.imported_predictions, 3);
        return Ok(sentiment_response(
            request.text,
            model_id,
            TextClassificationRuntime::ImportedPredictions,
            predictions,
            SentimentLabels::THREE_CLASS,
        ));
    }

    missing_model("sentiment requires a local model or imported predictions")
}

/// Runs zero-shot classification from imported predictions. Local models and backends
/// run through [`zero_shot_classify_with_context`].
pub fn zero_shot_classify(
    request: ZeroShotClassificationRequest,
) -> Result<ZeroShotClassificationResponse> {
    ensure_non_empty(&request.text, "text")?;
    if request.labels.is_empty() {
        return Err(DetectError::InvalidArgument(
            "zero-shot request must include at least one label".to_string(),
        ));
    }
    let model_id = selected_model(&request.model, DEFAULT_ZERO_SHOT_MODEL);
    let hypotheses = hypotheses(&request);

    if !request.imported_predictions.is_empty() {
        return Ok(ZeroShotClassificationResponse {
            accepted: true,
            operation: "zero-shot".to_string(),
            text: request.text,
            model_id,
            runtime: TextClassificationRuntime::ImportedPredictions,
            predictions: normalize_predictions(request.imported_predictions, request.labels.len()),
            hypotheses,
        });
    }

    missing_model("zero-shot classification requires a local model or imported predictions")
}

fn selected_model(selection: &ModelSelection, default_model: &str) -> String {
    selection
        .model_id
        .clone()
        .unwrap_or_else(|| default_model.to_string())
}

fn hypotheses(request: &ZeroShotClassificationRequest) -> Vec<String> {
    request
        .labels
        .iter()
        .map(|label| request.hypothesis_template.replace("{}", label))
        .collect()
}

fn ensure_non_empty(value: &str, name: &str) -> Result<()> {
    if value.trim().is_empty() {
        return Err(DetectError::InvalidArgument(format!(
            "request body must include a non-empty `{name}` string"
        )));
    }
    Ok(())
}

fn missing_model<T>(message: &str) -> Result<T> {
    Err(DetectError::InvalidArgument(format!(
        "missing_model: {message}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use crate::{FallbackPolicy, ImportedPrediction, RawPrediction};

    struct FakeClassifier;

    impl SequenceClassifier for FakeClassifier {
        fn classify_text(&mut self, _text: &str, labels: &[String]) -> Result<Vec<RawPrediction>> {
            Ok(labels
                .iter()
                .enumerate()
                .map(|(index, label)| RawPrediction {
                    label: Some(label.clone()),
                    score: Some(1.0 / (index + 1) as f32),
                    ..RawPrediction::default()
                })
                .collect())
        }

        fn runtime(&self) -> TextClassificationRuntime {
            TextClassificationRuntime::ImportedPredictions
        }
    }

    struct FakePairClassifier;

    impl PairSequenceClassifier for FakePairClassifier {
        fn classify_pairs(
            &mut self,
            _premise: &str,
            hypotheses: &[String],
        ) -> Result<Vec<RawPrediction>> {
            Ok(hypotheses
                .iter()
                .enumerate()
                .map(|(index, hypothesis)| RawPrediction {
                    label: Some(hypothesis.clone()),
                    score: Some((hypotheses.len() - index) as f32),
                    ..RawPrediction::default()
                })
                .collect())
        }

        fn runtime(&self) -> TextClassificationRuntime {
            TextClassificationRuntime::ImportedPredictions
        }
    }

    #[test]
    fn classification_without_a_model_fails_instead_of_scoring_label_words() {
        let error = classify_text(TextClassificationRequest {
            text: "rust text classification".to_string(),
            labels: vec!["classification".to_string(), "music".to_string()],
            top_k: 2,
            multi_label: false,
            model: ModelSelection::default(),
            imported_predictions: Vec::new(),
        })
        .expect_err("no model");
        assert!(error.to_string().contains("missing_model"), "{error}");
        let error = analyze_sentiment(SentimentRequest {
            text: "great work".to_string(),
            model: ModelSelection::default(),
            imported_predictions: Vec::new(),
        })
        .expect_err("no model");
        assert!(error.to_string().contains("missing_model"), "{error}");
        for removed in ["lexical_fallback", "fast_fallback"] {
            assert!(serde_json::from_value::<FallbackPolicy>(serde_json::json!(removed)).is_err());
        }
    }

    #[test]
    fn zero_shot_builds_hypotheses() {
        let response = zero_shot_classify(ZeroShotClassificationRequest {
            text: "rust text".to_string(),
            labels: vec!["code".to_string(), "music".to_string()],
            hypothesis_template: "This is about {}.".to_string(),
            model: ModelSelection::default(),
            imported_predictions: vec![ImportedPrediction {
                kind: None,
                label: "code".to_string(),
                text: None,
                score: 0.9,
                attributes: BTreeMap::new(),
            }],
        })
        .expect("zero shot");
        assert_eq!(response.hypotheses[0], "This is about code.");
    }

    #[test]
    fn context_classification_uses_supplied_backend() {
        let mut classifier = FakeClassifier;
        let mut context = TextClassificationExecutionContext::with_classifier(&mut classifier);
        let response = classify_text_with_context(
            TextClassificationRequest {
                text: "hello".to_string(),
                labels: vec!["a".to_string(), "b".to_string()],
                top_k: 2,
                multi_label: false,
                model: ModelSelection::default(),
                imported_predictions: Vec::new(),
            },
            &mut context,
        )
        .expect("context classify");
        assert_eq!(
            response.runtime,
            TextClassificationRuntime::ImportedPredictions
        );
        assert_eq!(response.predictions[0].label, "a");
    }

    #[test]
    fn zero_shot_context_uses_pair_classifier() {
        let mut pair_classifier = FakePairClassifier;
        let mut context =
            TextClassificationExecutionContext::with_pair_classifier(&mut pair_classifier);
        let response = zero_shot_classify_with_context(
            ZeroShotClassificationRequest {
                text: "rust text".to_string(),
                labels: vec!["code".to_string(), "music".to_string()],
                hypothesis_template: "This text is about {}.".to_string(),
                model: ModelSelection::default(),
                imported_predictions: Vec::new(),
            },
            &mut context,
        )
        .expect("zero shot context");
        assert_eq!(
            response.runtime,
            TextClassificationRuntime::ImportedPredictions
        );
        assert_eq!(response.predictions[0].label, "code");
        assert_eq!(response.hypotheses[0], "This text is about code.");
    }

    #[test]
    fn default_context_does_not_run_local_models() {
        let error = classify_text_with_context(
            TextClassificationRequest {
                text: "rust is reliable".to_string(),
                labels: Vec::new(),
                top_k: 2,
                multi_label: false,
                model: ModelSelection::default(),
                imported_predictions: Vec::new(),
            },
            &mut TextClassificationExecutionContext::default(),
        )
        .expect_err("no model");
        assert!(error.to_string().contains("missing_model"), "{error}");
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn zero_shot_local_model_respects_auto_download_false() {
        let temp = tempfile::tempdir().unwrap();
        let error = zero_shot_classify_with_context(
            ZeroShotClassificationRequest {
                text: "Rust package workflows".to_string(),
                labels: vec!["software".to_string(), "music".to_string()],
                hypothesis_template: "This text is about {}.".to_string(),
                model: ModelSelection {
                    model_id: Some("xenova-bart-large-mnli-onnx".to_string()),
                    fallback_policy: FallbackPolicy::Error,
                    ..ModelSelection::default()
                },
                imported_predictions: Vec::new(),
            },
            &mut TextClassificationExecutionContext::with_local_models(
                model_runtime::ModelBundleResolveOptions {
                    bundle_root: temp.path().join("bundles"),
                    auto_download: false,
                    ..Default::default()
                },
            ),
        )
        .unwrap_err()
        .to_string();

        assert!(error.contains("missing model bundle `xenova-bart-large-mnli-onnx`"));
        assert!(error.contains("autoDownload is false"));
    }
}

//! Answers a question from supplied context: imported predictions first, then a
//! caller-supplied backend, then the local ONNX model. Without any of them it fails.

use std::collections::BTreeMap;

use media_core::{DetectError, Result};

use crate::local::run_local_qa;
use crate::{
    AnswerPrediction, ModelSelection, QuestionAnsweringBackend, QuestionAnsweringBatchItem,
    QuestionAnsweringBatchRequest, QuestionAnsweringBatchResponse, QuestionAnsweringRequest,
    QuestionAnsweringResponse, QuestionAnsweringRuntime, RawPrediction, TextSpanRef,
};

/// Execution configuration for QA: a caller-supplied backend and the local model bundle
/// policy. Requests stay backend-neutral; where a model comes from (bundle root,
/// downloads, cache, credentials, retries) is configured here, not in the request.
///
/// Build it with `..Default::default()` so the feature-gated `local_models` field does
/// not break struct literals when another crate enables `local-onnx`.
#[derive(Default)]
pub struct QuestionAnsweringExecutionContext<'a> {
    /// Optional question-answering backend.
    pub qa: Option<&'a mut dyn QuestionAnsweringBackend>,
    /// Bundle policy for the local ONNX model (selected by [`ModelSelection::model_id`],
    /// default `roberta-base-squad2-onnx`) that runs when no backend or imported
    /// predictions are supplied. `None` uses the foundation defaults.
    #[cfg(feature = "local-onnx")]
    pub local_models: Option<model_runtime::ModelBundleResolveOptions>,
}

impl<'a> QuestionAnsweringExecutionContext<'a> {
    /// Context that answers with `qa` instead of the local model.
    #[allow(clippy::needless_update)] // `local_models` exists only with `local-onnx`
    pub fn with_backend(qa: &'a mut dyn QuestionAnsweringBackend) -> Self {
        Self {
            qa: Some(qa),
            ..Self::default()
        }
    }

    /// Context that resolves the local model with `options`.
    #[cfg(feature = "local-onnx")]
    pub fn with_local_models(options: model_runtime::ModelBundleResolveOptions) -> Self {
        Self {
            local_models: Some(options),
            ..Self::default()
        }
    }
}

/// Answers questions with an optional QA backend.
pub fn answer_question_with_context(
    request: QuestionAnsweringRequest,
    context: &mut QuestionAnsweringExecutionContext<'_>,
) -> Result<QuestionAnsweringResponse> {
    ensure_non_empty(&request.question, "question")?;
    ensure_non_empty(&request.context, "context")?;
    if !request.imported_predictions.is_empty() {
        return answer_question(request);
    }
    let model_id = reported_model_id(&request.model);
    if let Some(qa) = context.qa.as_deref_mut() {
        let runtime = qa.runtime();
        let answers = ranked_answers(
            qa.answer(&request.question, &request.context)?,
            request.top_k,
        );
        return Ok(QuestionAnsweringResponse {
            accepted: true,
            operation: "question-answer".to_string(),
            question: request.question,
            model_id,
            runtime,
            answers,
        });
    }
    run_local_qa(&request, context)
}

/// Answers from imported predictions, or runs the local ONNX model with the foundation
/// default bundle policy. Use [`answer_question_with_context`] to choose the policy.
pub fn answer_question(request: QuestionAnsweringRequest) -> Result<QuestionAnsweringResponse> {
    ensure_non_empty(&request.question, "question")?;
    ensure_non_empty(&request.context, "context")?;
    let model_id = reported_model_id(&request.model);

    if !request.imported_predictions.is_empty() {
        let imported = request
            .imported_predictions
            .into_iter()
            .map(|prediction| RawPrediction {
                text: prediction.text,
                score: Some(prediction.score),
                attributes: prediction.attributes,
                ..RawPrediction::default()
            });
        let answers = ranked_answers(imported, request.top_k);
        return Ok(QuestionAnsweringResponse {
            accepted: true,
            operation: "question-answer".to_string(),
            question: request.question,
            model_id,
            runtime: QuestionAnsweringRuntime::ImportedPredictions,
            answers,
        });
    }

    // No heuristic answer fallback: a missing or unloadable model is an error.
    run_local_qa(&request, &QuestionAnsweringExecutionContext::default())
}

/// Runs multiple imported-span QA requests and returns item-level errors.
pub fn answer_question_batch(
    request: QuestionAnsweringBatchRequest,
) -> Result<QuestionAnsweringBatchResponse> {
    if request.requests.is_empty() {
        return Err(DetectError::InvalidArgument(
            "batch QA request must include at least one request".to_string(),
        ));
    }

    let mut successes = 0;
    let mut failures = 0;
    let results = request
        .requests
        .into_iter()
        .enumerate()
        .map(|(index, item)| match answer_question(item) {
            Ok(response) => {
                successes += 1;
                QuestionAnsweringBatchItem {
                    index,
                    accepted: true,
                    response: Some(response),
                    error: None,
                }
            }
            Err(error) => {
                failures += 1;
                QuestionAnsweringBatchItem {
                    index,
                    accepted: false,
                    response: None,
                    error: Some(error.to_string()),
                }
            }
        })
        .collect();

    Ok(QuestionAnsweringBatchResponse {
        accepted: true,
        operation: "question-answer-batch".to_string(),
        successes,
        failures,
        results,
    })
}

/// The model id reported for a caller-supplied backend or imported predictions. The local
/// model reports its preset, `roberta-base-squad2-onnx`.
fn reported_model_id(selection: &ModelSelection) -> String {
    selection
        .model_id
        .clone()
        .unwrap_or_else(|| "roberta-base-squad2".to_string())
}

pub(crate) fn ensure_non_empty(value: &str, name: &str) -> Result<()> {
    if value.trim().is_empty() {
        return Err(DetectError::InvalidArgument(format!(
            "request body must include a non-empty `{name}` string"
        )));
    }
    Ok(())
}

/// Answers with a text, best score first, at most `top_k` (at least one).
pub(crate) fn ranked_answers(
    predictions: impl IntoIterator<Item = RawPrediction>,
    top_k: usize,
) -> Vec<AnswerPrediction> {
    let mut answers = predictions
        .into_iter()
        .filter_map(|prediction| {
            let answer = prediction.text?;
            Some(AnswerPrediction {
                answer,
                score: prediction.score.unwrap_or(0.0),
                span: span_from_attributes(&prediction.attributes),
            })
        })
        .collect::<Vec<_>>();
    answers.sort_by(|left, right| right.score.total_cmp(&left.score));
    answers.truncate(top_k.max(1));
    answers
}

fn span_from_attributes(attributes: &BTreeMap<String, String>) -> Option<TextSpanRef> {
    let byte_start = attributes.get("byte_start")?.parse().ok()?;
    let byte_end = attributes.get("byte_end")?.parse().ok()?;
    let char_start = attributes
        .get("char_start")
        .and_then(|value| value.parse().ok())
        .unwrap_or(byte_start);
    let char_end = attributes
        .get("char_end")
        .and_then(|value| value.parse().ok())
        .unwrap_or(byte_end);
    Some(TextSpanRef {
        byte_start,
        byte_end,
        char_start,
        char_end,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "local-onnx")]
    use crate::ModelBundleResolveOptions;
    use crate::{ImportedAnswerPrediction, QuestionAnsweringFallbackPolicy};

    struct FakeQa;

    impl QuestionAnsweringBackend for FakeQa {
        fn answer(&mut self, _question: &str, _context: &str) -> Result<Vec<RawPrediction>> {
            let mut attributes = BTreeMap::new();
            attributes.insert("byte_start".to_string(), "0".to_string());
            attributes.insert("byte_end".to_string(), "5".to_string());
            Ok(vec![RawPrediction {
                text: Some("Alice".to_string()),
                score: Some(0.8),
                attributes,
                ..RawPrediction::default()
            }])
        }

        fn runtime(&self) -> QuestionAnsweringRuntime {
            QuestionAnsweringRuntime::ImportedPredictions
        }
    }

    #[test]
    fn imported_answers_are_sorted() {
        let response = answer_question(QuestionAnsweringRequest {
            question: "Who?".to_string(),
            context: "Alice wrote it.".to_string(),
            top_k: 1,
            model: ModelSelection::default(),
            imported_predictions: vec![
                ImportedAnswerPrediction {
                    text: Some("Bob".to_string()),
                    score: 0.2,
                    kind: None,
                    label: None,
                    attributes: BTreeMap::new(),
                },
                ImportedAnswerPrediction {
                    text: Some("Alice".to_string()),
                    score: 0.9,
                    kind: None,
                    label: None,
                    attributes: BTreeMap::new(),
                },
            ],
            fallback_policy: None,
        })
        .expect("answer");
        assert_eq!(response.answers[0].answer, "Alice");
    }

    #[test]
    fn context_qa_uses_supplied_backend() {
        let mut qa = FakeQa;
        let mut context = QuestionAnsweringExecutionContext::with_backend(&mut qa);
        let response = answer_question_with_context(
            QuestionAnsweringRequest {
                question: "Who?".to_string(),
                context: "Alice wrote it.".to_string(),
                top_k: 1,
                model: ModelSelection::default(),
                imported_predictions: Vec::new(),
                fallback_policy: None,
            },
            &mut context,
        )
        .expect("context answer");
        assert_eq!(response.answers[0].answer, "Alice");
        assert_eq!(
            response.runtime,
            QuestionAnsweringRuntime::ImportedPredictions
        );
    }

    #[test]
    fn missing_qa_model_fails_instead_of_answering_heuristically() {
        let bundle_root = std::env::temp_dir().join(format!(
            "text-qa-no-model-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        #[cfg(feature = "local-onnx")]
        let mut context =
            QuestionAnsweringExecutionContext::with_local_models(ModelBundleResolveOptions {
                auto_download: false,
                bundle_root,
                ..ModelBundleResolveOptions::default()
            });
        #[cfg(not(feature = "local-onnx"))]
        let mut context = {
            let _ = bundle_root;
            QuestionAnsweringExecutionContext::default()
        };
        let result = answer_question_with_context(
            QuestionAnsweringRequest {
                question: "Which ownership model?".to_string(),
                context: "Rust has ownership and deterministic package workflows.".to_string(),
                top_k: 1,
                model: ModelSelection::default(),
                imported_predictions: Vec::new(),
                fallback_policy: None,
            },
            &mut context,
        );
        assert!(result.is_err());
        assert!(
            serde_json::from_value::<QuestionAnsweringFallbackPolicy>(serde_json::json!(
                "heuristicIfUnavailable"
            ))
            .is_err()
        );
    }

    #[test]
    fn batch_qa_returns_item_level_results() {
        let response = answer_question_batch(QuestionAnsweringBatchRequest {
            requests: vec![
                QuestionAnsweringRequest {
                    question: "Who?".to_string(),
                    context: "Alice wrote it.".to_string(),
                    top_k: 1,
                    model: ModelSelection::default(),
                    imported_predictions: vec![ImportedAnswerPrediction {
                        text: Some("Alice".to_string()),
                        score: 0.9,
                        kind: None,
                        label: None,
                        attributes: BTreeMap::new(),
                    }],
                    fallback_policy: None,
                },
                QuestionAnsweringRequest {
                    question: "".to_string(),
                    context: "Missing question.".to_string(),
                    top_k: 1,
                    model: ModelSelection::default(),
                    imported_predictions: Vec::new(),
                    fallback_policy: None,
                },
            ],
        })
        .expect("batch");

        assert_eq!(response.successes, 1);
        assert_eq!(response.failures, 1);
        assert!(response.results[0].accepted);
        assert!(!response.results[1].accepted);
    }
}

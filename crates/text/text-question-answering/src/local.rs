//! The local ONNX model: resolution and the per-process session cache.

#[cfg(feature = "local-onnx")]
use std::path::PathBuf;

use media_core::{DetectError, Result};

#[cfg(feature = "local-onnx")]
use crate::{
    execution::span_from_attributes, AnswerPrediction, OnnxQuestionAnswerer,
    QuestionAnsweringBackend, QuestionAnsweringDecodeOptions, QuestionAnsweringRuntime,
};
use crate::{
    QuestionAnsweringExecutionContext, QuestionAnsweringRequest, QuestionAnsweringResponse,
};

#[cfg(not(feature = "local-onnx"))]
fn unsupported_runtime<T>(message: &str) -> Result<T> {
    Err(DetectError::InvalidArgument(format!(
        "unsupported_runtime: {message}"
    )))
}

pub(crate) fn run_local_qa(
    request: &QuestionAnsweringRequest,
    context: &QuestionAnsweringExecutionContext<'_>,
) -> Result<QuestionAnsweringResponse> {
    #[cfg(feature = "local-onnx")]
    {
        use model_runtime::ModelPreset;

        let model_id = request.model.model_id.clone().unwrap_or_else(|| {
            ModelPreset::OnnxCommunityRobertaBaseSquad2
                .as_str()
                .to_string()
        });
        let preset = model_id
            .parse::<ModelPreset>()
            .map_err(|error| DetectError::InvalidArgument(error.to_string()))?;
        let resolve_options = context.local_models.clone().unwrap_or_default();
        let qa = local_question_answerer(preset, &resolve_options)?;
        let mut qa = qa
            .lock()
            .map_err(|_| DetectError::Source("question answerer lock poisoned".to_string()))?;
        qa.set_decode_options(QuestionAnsweringDecodeOptions {
            max_answer_len: 30,
            top_k: request.top_k.max(1),
            min_score: None,
        });
        let mut answers = qa
            .answer(&request.question, &request.context)?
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
        answers.truncate(request.top_k.max(1));
        Ok(QuestionAnsweringResponse {
            accepted: true,
            operation: "question-answer".to_string(),
            question: request.question.clone(),
            model_id,
            runtime: QuestionAnsweringRuntime::Onnx,
            answers,
        })
    }
    #[cfg(not(feature = "local-onnx"))]
    {
        let _ = (request, context);
        unsupported_runtime(
            "native question answering is server-only and requires the `local-onnx` feature",
        )
    }
}

/// Loaded ONNX answerers keyed by bundle root and preset; each model and tokenizer is read
/// from disk once per process. The ONNX session needs `&mut`, so callers take the lock.
#[cfg(feature = "local-onnx")]
fn local_question_answerer(
    preset: model_runtime::ModelPreset,
    resolve_options: &model_runtime::ModelBundleResolveOptions,
) -> Result<std::sync::Arc<std::sync::Mutex<OnnxQuestionAnswerer>>> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    type Cache = Mutex<HashMap<(PathBuf, &'static str), Arc<Mutex<OnnxQuestionAnswerer>>>>;
    static ANSWERERS: OnceLock<Cache> = OnceLock::new();
    let key = (resolve_options.bundle_root.clone(), preset.as_str());
    let cache = ANSWERERS.get_or_init(Default::default);
    if let Some(answerer) = cache.lock().ok().and_then(|cache| cache.get(&key).cloned()) {
        return Ok(answerer);
    }
    let bundle = model_runtime::resolve_or_download_bundle(&preset.spec(), resolve_options)
        .map_err(|error| DetectError::Source(error.to_string()))?;
    let answerer = Arc::new(Mutex::new(OnnxQuestionAnswerer::from_bundle(bundle)?));
    if let Ok(mut cache) = cache.lock() {
        cache.insert(key, answerer.clone());
    }
    Ok(answerer)
}

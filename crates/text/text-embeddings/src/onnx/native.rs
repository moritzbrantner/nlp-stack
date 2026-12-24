//! In-process ONNX Runtime execution.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use text_core::{DetectError, Result};

use super::OnnxTextEmbeddingRunner;
use crate::{invalid_argument, tokenizer::TokenizedText};

#[derive(Debug)]
/// Data type for native ONNX runner.
pub struct NativeOnnxRunner {
    session: Mutex<runtime_onnx::OnnxSession>,
    model_path: PathBuf,
}

impl NativeOnnxRunner {
    /// Creates a new value.
    pub fn new(model_path: impl AsRef<Path>) -> Result<Self> {
        let model_path = model_path.as_ref().to_path_buf();
        let timing_enabled = onnx_timing_enabled();
        let started = timing_enabled.then(Instant::now);
        let session = runtime_onnx::OnnxSession::from_file_with_options(
            &model_path,
            runtime_onnx::OnnxSessionOptions {
                graph_optimization: runtime_onnx::OnnxGraphOptimization::Disable,
                execution_provider: runtime_onnx::OnnxExecutionProvider::Cpu,
            },
        );
        if let Some(started) = started {
            log_onnx_stage_timing(
                "NativeOnnxRunner::new",
                &model_path,
                started.elapsed(),
                session.is_ok(),
            );
        }
        Ok(Self {
            session: Mutex::new(session.map_err(runtime_onnx_error)?),
            model_path,
        })
    }

    fn run_first_f32_output(&self, tokens: &TokenizedText) -> Result<(Vec<f32>, Vec<usize>)> {
        use runtime_onnx::{OnnxRunner, OnnxTensor, OnnxTensorValue};

        let mut session = self
            .session
            .lock()
            .map_err(|_| DetectError::Source("ONNX session mutex was poisoned".to_string()))?;
        let metadata = session.metadata().map_err(runtime_onnx_error)?;
        let input_names = metadata
            .inputs
            .iter()
            .map(|input| input.name.clone())
            .collect::<Vec<_>>();
        let shape = vec![1, tokens.input_ids.len()];
        let mut inputs = Vec::new();
        if input_names.iter().any(|name| name == "input_ids") {
            inputs.push(runtime_onnx::OnnxNamedTensor {
                name: "input_ids".to_string(),
                tensor: OnnxTensorValue::I64(
                    OnnxTensor::new(shape.clone(), tokens.input_ids.clone())
                        .map_err(runtime_onnx_error)?,
                ),
            });
        }
        if input_names.iter().any(|name| name == "attention_mask") {
            inputs.push(runtime_onnx::OnnxNamedTensor {
                name: "attention_mask".to_string(),
                tensor: OnnxTensorValue::I64(
                    OnnxTensor::new(shape.clone(), tokens.attention_mask.clone())
                        .map_err(runtime_onnx_error)?,
                ),
            });
        }
        if input_names.iter().any(|name| name == "token_type_ids") {
            if let Some(token_type_ids) = &tokens.token_type_ids {
                inputs.push(runtime_onnx::OnnxNamedTensor {
                    name: "token_type_ids".to_string(),
                    tensor: OnnxTensorValue::I64(
                        OnnxTensor::new(shape, token_type_ids.clone())
                            .map_err(runtime_onnx_error)?,
                    ),
                });
            }
        }
        if inputs.is_empty() {
            return Err(invalid_argument(
                "ONNX text model does not expose a supported text input",
            ));
        }
        if onnx_timing_enabled() {
            log_onnx_stage_event("NativeOnnxRunner::session.run", &self.model_path, "start");
        }
        let outputs = session.run(inputs).map_err(runtime_onnx_error)?;
        let output = runtime_onnx::first_f32_output(&outputs).map_err(runtime_onnx_error)?;
        Ok((output.values.clone(), output.shape.clone()))
    }
}

impl OnnxTextEmbeddingRunner for NativeOnnxRunner {
    fn run_embeddings(&self, tokens: &TokenizedText) -> Result<(Vec<f32>, Vec<usize>)> {
        self.run_first_f32_output(tokens)
    }
}

fn runtime_onnx_error(error: runtime_onnx::OnnxRuntimeError) -> DetectError {
    match error {
        runtime_onnx::OnnxRuntimeError::InvalidArgument(message)
        | runtime_onnx::OnnxRuntimeError::InvalidTensorShape(message) => invalid_argument(message),
        runtime_onnx::OnnxRuntimeError::Io(error) => DetectError::Io(error),
        other => DetectError::Source(other.to_string()),
    }
}

/// Whether `TEXT_EMBEDDINGS_ONNX_TIMING` asks for stage logs on stderr.
fn onnx_timing_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("TEXT_EMBEDDINGS_ONNX_TIMING")
            .map(|value| {
                let value = value.to_string_lossy();
                !value.is_empty() && value != "0" && !value.eq_ignore_ascii_case("false")
            })
            .unwrap_or(false)
    })
}

fn log_onnx_stage_timing(stage: &str, model_path: &Path, elapsed: std::time::Duration, ok: bool) {
    eprintln!(
        "text-embeddings onnx timing: stage={stage} model={} elapsed_ms={} status={}",
        model_path.display(),
        elapsed.as_millis(),
        if ok { "ok" } else { "err" }
    );
}

fn log_onnx_stage_event(stage: &str, model_path: &Path, event: &str) {
    eprintln!(
        "text-embeddings onnx timing: stage={stage} model={} event={event}",
        model_path.display()
    );
}

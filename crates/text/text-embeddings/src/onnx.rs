//! ONNX text embedder over any [`OnnxTextEmbeddingRunner`].

#[cfg(feature = "onnx")]
mod native;

#[cfg(feature = "tokenizers")]
use std::path::PathBuf;

#[cfg(feature = "model-bundles")]
use model_runtime::ModelBundle;
#[cfg(feature = "tokenizers")]
use text_core::AnnotationProvenance;
use text_core::{DetectError, Result};

#[cfg(feature = "onnx")]
pub use native::NativeOnnxRunner;

#[cfg(feature = "model-bundles")]
use crate::bundle::{
    embedding_dimensions_from_config_path, first_bundle_file_with_extension,
    model_max_tokens_from_config_path, required_bundle_file,
};
#[cfg(feature = "model-bundles")]
use crate::invalid_argument;
use crate::tokenizer::TokenizedText;
#[cfg(feature = "tokenizers")]
use crate::{
    pool_embedding_output, tokenizer::TokenizerBundle, DenseVector, EmbeddingInputKind,
    EmbeddingModelInfo, EmbeddingPrompts, PoolingStrategy, SentenceEmbedder, TextEmbeddingBackend,
    TextEmbeddingBackendKind, TextEmbeddingMetadata,
};

/// Trait for ONNX text embedding runner implementations.
pub trait OnnxTextEmbeddingRunner {
    /// Runs embeddings.
    fn run_embeddings(&self, tokens: &TokenizedText) -> Result<(Vec<f32>, Vec<usize>)>;
}

#[derive(Debug, Clone, Default)]
/// Data type for unavailable ONNX runner.
pub struct UnavailableOnnxRunner;

impl OnnxTextEmbeddingRunner for UnavailableOnnxRunner {
    fn run_embeddings(&self, _tokens: &TokenizedText) -> Result<(Vec<f32>, Vec<usize>)> {
        Err(DetectError::Source(
            "native ONNX execution is unavailable; construct with a runner or enable an executor"
                .to_string(),
        ))
    }
}

#[cfg(feature = "tokenizers")]
#[derive(Debug, Clone)]
/// Data type for ONNX text embedder.
pub struct OnnxTextEmbedder<R = UnavailableOnnxRunner> {
    tokenizer: TokenizerBundle,
    runner: R,
    pooling: PoolingStrategy,
    normalize: bool,
    model_name: String,
    dimensions: Option<usize>,
    max_tokens: Option<usize>,
    revision: Option<String>,
    prompts: EmbeddingPrompts,
}

#[cfg(all(
    feature = "tokenizers",
    feature = "model-bundles",
    not(feature = "onnx")
))]
impl OnnxTextEmbedder<UnavailableOnnxRunner> {
    /// Builds this value from bundle.
    pub fn from_bundle(bundle: ModelBundle) -> Result<Self> {
        Self::from_runner(bundle, UnavailableOnnxRunner)
    }
}

#[cfg(all(feature = "tokenizers", feature = "onnx", feature = "model-bundles"))]
impl OnnxTextEmbedder<NativeOnnxRunner> {
    /// Builds this value from bundle.
    pub fn from_bundle(bundle: ModelBundle) -> Result<Self> {
        let info = validate_onnx_bundle(&bundle)?;
        Self::from_runner(bundle, NativeOnnxRunner::new(info.model_path)?)
    }
}

#[cfg(all(feature = "tokenizers", feature = "model-bundles"))]
impl<R: OnnxTextEmbeddingRunner> OnnxTextEmbedder<R> {
    /// Builds this value from runner.
    pub fn from_runner(bundle: ModelBundle, runner: R) -> Result<Self> {
        let info = validate_onnx_bundle(&bundle)?;
        let max_tokens = model_max_tokens_from_config_path(&info.config_path)?;
        let mut tokenizer = TokenizerBundle::new(info.tokenizer_path);
        tokenizer.max_length = max_tokens;
        Ok(Self {
            tokenizer,
            runner,
            pooling: PoolingStrategy::Mean,
            normalize: true,
            revision: Some(bundle.manifest.revision.clone()),
            prompts: EmbeddingPrompts::none(),
            model_name: bundle.manifest.name,
            dimensions: embedding_dimensions_from_config_path(&info.config_path)?,
            max_tokens,
        })
    }
}

#[cfg(feature = "tokenizers")]
impl<R: OnnxTextEmbeddingRunner> OnnxTextEmbedder<R> {
    /// Returns pooling.
    pub fn pooling(mut self, pooling: PoolingStrategy) -> Self {
        self.pooling = pooling;
        self
    }

    /// Normalizes this value.
    pub fn normalize(mut self, normalize: bool) -> Self {
        self.normalize = normalize;
        self
    }

    /// Sets the per-role prefixes the model expects (see [`EmbeddingInputKind`]).
    pub fn prompts(mut self, prompts: EmbeddingPrompts) -> Self {
        self.prompts = prompts;
        self
    }

    /// Returns embed tokenized.
    pub fn embed_tokenized(&self, tokens: &TokenizedText) -> Result<DenseVector> {
        let (values, shape) = self.runner.run_embeddings(tokens)?;
        pool_embedding_output(
            &values,
            &shape,
            &tokens.attention_mask,
            self.pooling,
            self.normalize,
        )
    }
}

#[cfg(feature = "tokenizers")]
impl<R: OnnxTextEmbeddingRunner> TextEmbeddingBackend for OnnxTextEmbedder<R> {
    fn embed_text(&self, text: &str) -> Result<DenseVector> {
        let tokens = self
            .tokenizer
            .tokenize(&self.prompts.apply(EmbeddingInputKind::Symmetric, text))?;
        self.embed_tokenized(&tokens)
    }

    fn embed_inputs(&self, texts: &[&str], kind: EmbeddingInputKind) -> Result<Vec<DenseVector>> {
        texts
            .iter()
            .map(|text| {
                let tokens = self.tokenizer.tokenize(&self.prompts.apply(kind, text))?;
                self.embed_tokenized(&tokens)
            })
            .collect()
    }

    fn metadata(&self) -> TextEmbeddingMetadata {
        TextEmbeddingMetadata {
            backend: TextEmbeddingBackendKind::Onnx,
            provenance: AnnotationProvenance::Model,
            model_name: Some(self.model_name.clone()),
            dimensions: self.dimensions,
        }
    }

    fn model_info(&self) -> EmbeddingModelInfo {
        EmbeddingModelInfo {
            model_name: self.model_name.clone(),
            backend: TextEmbeddingBackendKind::Onnx,
            dimensions: self.dimensions.unwrap_or(0),
            normalized: self.normalize,
            max_tokens: self.max_tokens.or(self.tokenizer.max_length),
            revision: self.revision.clone(),
            pooling: Some(self.pooling),
        }
    }
}

#[cfg(feature = "tokenizers")]
impl<R: OnnxTextEmbeddingRunner> SentenceEmbedder for OnnxTextEmbedder<R> {}

#[cfg(feature = "tokenizers")]
#[derive(Debug, Clone, PartialEq)]
/// Data type for ONNX bundle info.
pub struct OnnxBundleInfo {
    /// The config path value.
    pub config_path: PathBuf,
    /// The tokenizer path value.
    pub tokenizer_path: PathBuf,
    /// The model path value.
    pub model_path: PathBuf,
}

#[cfg(all(feature = "tokenizers", feature = "model-bundles"))]
/// Validates ONNX bundle.
pub fn validate_onnx_bundle(bundle: &ModelBundle) -> Result<OnnxBundleInfo> {
    let config_path = required_bundle_file(bundle, "config.json")?;
    let tokenizer_path = required_bundle_file(bundle, "tokenizer.json")?;
    let model_path = first_bundle_file_with_extension(bundle, "onnx").ok_or_else(|| {
        invalid_argument("ONNX text bundle must contain at least one `.onnx` model file")
    })?;
    Ok(OnnxBundleInfo {
        config_path,
        tokenizer_path,
        model_path,
    })
}

#[cfg(all(test, feature = "model-bundles"))]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn onnx_embedder_cuts_long_text_to_the_model_limit() {
        struct TokenCounter(std::sync::Arc<std::sync::Mutex<Vec<Vec<i64>>>>);
        impl OnnxTextEmbeddingRunner for TokenCounter {
            fn run_embeddings(&self, tokens: &TokenizedText) -> Result<(Vec<f32>, Vec<usize>)> {
                let len = tokens.input_ids.len();
                self.0.lock().unwrap().push(tokens.input_ids.clone());
                Ok((vec![1.0; len * 2], vec![1, len, 2]))
            }
        }

        let root = std::env::temp_dir().join(format!("onnx-limit-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let mut files = serde_json::Map::new();
        for (name, content) in [
            (
                "config.json",
                r#"{"model_type": "bert", "max_position_embeddings": 6, "hidden_size": 2}"#,
            ),
            (
                "tokenizer.json",
                r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                    "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
                    "post_processor": {"type": "BertProcessing", "sep": ["[SEP]", 2], "cls": ["[CLS]", 1]},
                    "decoder": null,
                    "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "a": 3}, "unk_token": "[UNK]"}}"#,
            ),
            ("model.onnx", "placeholder"),
        ] {
            fs::write(root.join(name), content).unwrap();
            files.insert(
                name.to_string(),
                serde_json::json!({"remote_path": name, "local_path": name, "size_bytes": content.len()}),
            );
        }
        let manifest = serde_json::json!({
            "schema_version": 1, "name": "limit", "repo_id": "local/limit", "revision": "main",
            "task": "text_embedding", "files": files,
        });
        fs::write(root.join("manifest.json"), manifest.to_string()).unwrap();
        let bundle = ModelBundle::load(&root).unwrap();

        let seen = std::sync::Arc::default();
        let embedder =
            OnnxTextEmbedder::from_runner(bundle, TokenCounter(std::sync::Arc::clone(&seen)))
                .unwrap();
        embedder.embed_text(&"a ".repeat(50)).unwrap();
        fs::remove_dir_all(root).unwrap();
        assert_eq!(*seen.lock().unwrap(), [vec![1, 3, 3, 3, 3, 2]]);
    }
}

#![doc = include_str!("../README.md")]

mod backend;
#[cfg(feature = "model-bundles")]
mod bundle;
#[cfg(all(feature = "candle", feature = "model-bundles"))]
mod candle;
mod cooccurrence;
mod imported;
mod onnx;
mod pooling;
mod presets;
mod search_index;
pub mod surface;
pub mod testing;
mod tokenizer;

pub use backend::{
    text_similarity, EmbeddingCacheHooks, EmbeddingInputKind, EmbeddingModelInfo, EmbeddingPrompts,
    NoEmbedder, SentenceEmbedder, TextEmbedderBackend, TextEmbeddingBackend,
    TextEmbeddingBackendKind, TextEmbeddingMetadata,
};
#[cfg(all(feature = "candle", feature = "model-bundles"))]
pub use candle::{CandleTextEmbedder, CANDLE_EMBEDDING_BATCH_SIZE};
pub use cooccurrence::{CooccurrenceConfig, CooccurrenceGraph, RelatedTerm};
pub use imported::{ImportedEmbedder, ImportedEmbedding, ImportedEmbeddingModel};
#[cfg(all(feature = "tokenizers", feature = "model-bundles"))]
pub use onnx::validate_onnx_bundle;
#[cfg(feature = "onnx")]
pub use onnx::NativeOnnxRunner;
#[cfg(feature = "tokenizers")]
pub use onnx::{OnnxBundleInfo, OnnxTextEmbedder};
pub use onnx::{OnnxTextEmbeddingRunner, UnavailableOnnxRunner};
pub use pooling::{pool_embedding_output, softmax, PoolingStrategy};
#[cfg(all(feature = "candle", feature = "model-bundles"))]
pub use presets::{load_embedding_preset, verify_bundle_digests, EmbeddingPresetLoadOptions};
pub use presets::{EmbeddingPresetFile, MultilingualEmbeddingPreset};
pub use search_index::{EmbeddingSearchIndex, SemanticIndex, SemanticMatch};
pub use tokenizer::TokenizedText;
/// Re-exports the dense vector API.
pub use vector_analysis_core::DenseVector;

use text_core::DetectError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Data type for text embedding config.
pub struct TextEmbeddingConfig {
    /// The dimensions value.
    pub dimensions: usize,
    /// The use idf value.
    pub use_idf: bool,
}

impl Default for TextEmbeddingConfig {
    fn default() -> Self {
        Self {
            dimensions: 128,
            use_idf: false,
        }
    }
}

pub(crate) fn invalid_argument(message: impl Into<String>) -> DetectError {
    DetectError::InvalidArgument(message.into())
}

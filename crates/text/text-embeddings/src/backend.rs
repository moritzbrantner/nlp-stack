//! The embedding seam: what a backend is asked for, what it reports about itself, and
//! direct pairwise similarity over any backend.

use serde::{Deserialize, Serialize};
use text_core::{AnnotationProvenance, Result, TextDocument};
use vector_analysis_core::cosine_similarity;

use crate::{invalid_argument, DenseVector, PoolingStrategy};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
/// Variants describing text embedding backend kind.
#[serde(rename_all = "snake_case")]
pub enum TextEmbeddingBackendKind {
    /// The deterministic hashing test fixture
    /// ([`testing::HashedFixtureEmbedder`](crate::testing::HashedFixtureEmbedder)).
    /// Reads the pre-#186 `hashed` name so existing persisted manifests still load.
    #[serde(alias = "hashed")]
    HashedFixture,
    /// The ONNX variant.
    Onnx,
    /// The candle variant.
    Candle,
    /// The cuda oxide variant.
    CudaOxide,
    /// The external variant.
    External,
    /// The custom variant.
    Custom,
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Data type for text embedding metadata.
pub struct TextEmbeddingMetadata {
    /// The backend value.
    pub backend: TextEmbeddingBackendKind,
    /// The provenance value.
    pub provenance: AnnotationProvenance,
    /// The model name value.
    pub model_name: Option<String>,
    /// The dimensions value.
    pub dimensions: Option<usize>,
}

impl Default for TextEmbeddingMetadata {
    fn default() -> Self {
        Self {
            backend: TextEmbeddingBackendKind::Custom,
            provenance: AnnotationProvenance::Derived,
            model_name: None,
            dimensions: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
/// Data type for embedding model info.
pub struct EmbeddingModelInfo {
    /// The model name value.
    pub model_name: String,
    /// The backend value.
    pub backend: TextEmbeddingBackendKind,
    /// The dimensions value.
    pub dimensions: usize,
    /// Whether vectors are normalized.
    #[serde(default = "default_normalized")]
    pub normalized: bool,
    /// Maximum supported token count when known.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Pinned model revision (for example a Hugging Face commit) when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// How token states are pooled into one vector, when the backend pools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pooling: Option<PoolingStrategy>,
}

impl Default for EmbeddingModelInfo {
    fn default() -> Self {
        Self {
            model_name: "custom".to_string(),
            backend: TextEmbeddingBackendKind::Custom,
            dimensions: 0,
            normalized: true,
            max_tokens: None,
            revision: None,
            pooling: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// What an embedded text is, for models trained with asymmetric inputs.
///
/// Retrieval models such as multilingual-e5 and Qwen3-Embedding expect queries and
/// passages to be formatted differently (`query: ` / `passage: ` prefixes, or a query
/// instruction). Callers say which role a text plays; the backend applies the
/// model's format, so callers cannot get the prefixes wrong.
pub enum EmbeddingInputKind {
    /// A search query that is compared against passages.
    Query,
    /// A passage or document that is stored and searched.
    Passage,
    /// A text compared with another text of the same kind (similarity, clustering).
    Symmetric,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
/// Per-role text prefixes a model expects before embedding.
pub struct EmbeddingPrompts {
    /// Prefix for [`EmbeddingInputKind::Query`].
    pub query: String,
    /// Prefix for [`EmbeddingInputKind::Passage`].
    pub passage: String,
    /// Prefix for [`EmbeddingInputKind::Symmetric`].
    pub symmetric: String,
}

impl EmbeddingPrompts {
    /// No prefixes: every role is embedded as-is.
    pub fn none() -> Self {
        Self::default()
    }

    /// The prefix for `kind`.
    pub fn prefix(&self, kind: EmbeddingInputKind) -> &str {
        match kind {
            EmbeddingInputKind::Query => &self.query,
            EmbeddingInputKind::Passage => &self.passage,
            EmbeddingInputKind::Symmetric => &self.symmetric,
        }
    }

    /// `text` with the prefix for `kind`.
    pub fn apply(&self, kind: EmbeddingInputKind, text: &str) -> String {
        format!("{}{text}", self.prefix(kind))
    }
}

fn default_normalized() -> bool {
    true
}

/// Trait for embedding cache hooks.
pub trait EmbeddingCacheHooks {
    /// Returns cache key for text.
    fn cache_key(&self, text: &str) -> Option<String>;
}

/// Trait for text embedding backend implementations.
///
/// [`Self::embed_text`] and [`Self::embed_batch`] embed symmetric text
/// ([`EmbeddingInputKind::Symmetric`]). Retrieval code embeds queries with
/// [`Self::embed_query`] and stored passages with [`Self::embed_passages`]; backends
/// whose model distinguishes the roles override [`Self::embed_inputs`].
pub trait TextEmbeddingBackend {
    /// Returns embed text.
    fn embed_text(&self, text: &str) -> Result<DenseVector>;

    /// Returns embed batch.
    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<DenseVector>> {
        texts.iter().map(|text| self.embed_text(text)).collect()
    }

    /// Embeds `texts` in the role `kind`. The default ignores the role, which is
    /// right for symmetric models.
    fn embed_inputs(&self, texts: &[&str], kind: EmbeddingInputKind) -> Result<Vec<DenseVector>> {
        let _ = kind;
        self.embed_batch(texts)
    }

    /// Embeds one search query.
    fn embed_query(&self, text: &str) -> Result<DenseVector> {
        self.embed_inputs(&[text], EmbeddingInputKind::Query)?
            .pop()
            .ok_or_else(|| invalid_argument("embedder returned no query vector"))
    }

    /// Embeds stored passages.
    fn embed_passages(&self, texts: &[&str]) -> Result<Vec<DenseVector>> {
        self.embed_inputs(texts, EmbeddingInputKind::Passage)
    }

    /// Returns metadata.
    fn metadata(&self) -> TextEmbeddingMetadata {
        TextEmbeddingMetadata::default()
    }

    /// Returns embed document.
    fn embed_document(&self, document: &TextDocument<'_>) -> Result<DenseVector> {
        self.embed_text(document.text)
    }

    /// Returns model info.
    fn model_info(&self) -> EmbeddingModelInfo {
        let metadata = self.metadata();
        EmbeddingModelInfo {
            model_name: metadata.model_name.unwrap_or_else(|| "custom".to_string()),
            backend: metadata.backend,
            dimensions: metadata.dimensions.unwrap_or(0),
            normalized: true,
            max_tokens: None,
            revision: None,
            pooling: None,
        }
    }

    /// Returns cache hooks.
    fn cache_hooks(&self) -> Option<&dyn EmbeddingCacheHooks> {
        None
    }
}

/// The embedder type of an index or workspace without an embedding model. It has
/// no values, so such an index provably never embeds anything (see text-index's
/// `TextIndex::lexical_only`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoEmbedder {}

impl TextEmbeddingBackend for NoEmbedder {
    fn embed_text(&self, _text: &str) -> Result<DenseVector> {
        match *self {}
    }

    fn metadata(&self) -> TextEmbeddingMetadata {
        match *self {}
    }
}

/// Trait alias-style marker for text embedders used by retrieval indexes.
pub trait TextEmbedderBackend: TextEmbeddingBackend {}

impl<T: TextEmbeddingBackend> TextEmbedderBackend for T {}

/// Trait for sentence embedding backend implementations.
pub trait SentenceEmbedder: TextEmbedderBackend {
    /// Returns embed sentences.
    fn embed_sentences(&self, sentences: &[String]) -> Result<Vec<DenseVector>> {
        sentences
            .iter()
            .map(|sentence| self.embed_text(sentence))
            .collect()
    }
}

/// Returns text similarity.
pub fn text_similarity<E: TextEmbeddingBackend + ?Sized>(
    left: &str,
    right: &str,
    embedder: &E,
) -> Result<f32> {
    let left = embedder.embed_text(left)?;
    let right = embedder.embed_text(right)?;
    cosine_similarity(left.as_slice(), right.as_slice())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::HashedFixtureEmbedder;

    #[test]
    fn embeds_and_compares_text() {
        let embedder = HashedFixtureEmbedder::default();
        let same_topic =
            text_similarity("rust cargo crates", "cargo rust package", &embedder).unwrap();
        let different_topic =
            text_similarity("rust cargo crates", "oranges bananas", &embedder).unwrap();
        assert!(same_topic > different_topic);
    }
}

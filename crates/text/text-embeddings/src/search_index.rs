//! Small in-memory collection search over any embedding backend.

use text_core::{segment_document_id, Result, TextDocument, TextSegment};
use vector_analysis_index::{SearchConfig, VectorRecord, VectorSearchIndex};

use crate::{invalid_argument, TextEmbeddingBackend, TextEmbeddingMetadata};

#[derive(Debug, Clone, PartialEq)]
/// Data type for semantic match.
pub struct SemanticMatch {
    /// Identifier for this value.
    pub id: String,
    /// Score assigned to this value.
    pub score: f32,
    /// The distance value.
    pub distance: f32,
    /// Metadata associated with this value.
    pub metadata: TextEmbeddingMetadata,
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for embedding search index.
pub struct EmbeddingSearchIndex<E> {
    embedder: E,
    vectors: VectorSearchIndex,
}

/// Type alias for semantic index.
pub type SemanticIndex<E> = EmbeddingSearchIndex<E>;

impl<E: TextEmbeddingBackend> EmbeddingSearchIndex<E> {
    /// Creates a new value.
    pub fn new(embedder: E) -> Self {
        Self {
            embedder,
            vectors: VectorSearchIndex::new(),
        }
    }

    /// Returns embedder.
    pub fn embedder(&self) -> &E {
        &self.embedder
    }

    /// Returns embedder mut.
    pub fn embedder_mut(&mut self) -> &mut E {
        &mut self.embedder
    }

    /// Returns backend metadata.
    pub fn backend_metadata(&self) -> TextEmbeddingMetadata {
        self.embedder.metadata()
    }

    /// Adds add document to this value.
    pub fn add_document(&mut self, id: impl Into<String>, text: &str) -> Result<()> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(invalid_argument("document id must not be empty"));
        }
        if self.vectors.records().iter().any(|record| record.id == id) {
            return Err(invalid_argument(format!(
                "document id `{id}` already exists"
            )));
        }
        let vector = self.embedder.embed_text(text)?;
        self.vectors.add(VectorRecord::new(id, vector))
    }

    /// Adds add text document to this value.
    pub fn add_text_document(&mut self, document: &TextDocument<'_>) -> Result<()> {
        let id = document.id.to_string();
        if id.trim().is_empty() {
            return Err(invalid_argument("document id must not be empty"));
        }
        if self.vectors.records().iter().any(|record| record.id == id) {
            return Err(invalid_argument(format!(
                "document id `{id}` already exists"
            )));
        }
        let vector = self.embedder.embed_document(document)?;
        self.vectors.add(VectorRecord::new(id, vector))
    }

    /// Adds add text segment to this value.
    pub fn add_text_segment(&mut self, stream_id: &str, segment: &TextSegment<'_>) -> Result<()> {
        validate_stream_id(stream_id)?;
        self.add_document(
            segment_document_id(stream_id, segment.segment_index),
            segment.text,
        )
    }

    /// Returns search.
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<SemanticMatch>> {
        let metadata = self.embedder.metadata();
        let query = self.embedder.embed_text(query)?;
        let results = self.vectors.search(
            &query,
            SearchConfig {
                limit,
                ..SearchConfig::default()
            },
        )?;
        Ok(results
            .into_iter()
            .map(|result| SemanticMatch {
                id: result.id,
                score: result.score,
                distance: result.distance,
                metadata: metadata.clone(),
            })
            .collect())
    }
}

pub(crate) fn validate_stream_id(stream_id: &str) -> Result<()> {
    if stream_id.trim().is_empty() {
        return Err(invalid_argument("stream id must not be empty"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::HashedFixtureEmbedder;
    use crate::{DenseVector, TextEmbeddingBackendKind, TextEmbeddingConfig};
    use text_core::{AnnotationProvenance, DetectError};

    #[derive(Debug, Clone)]
    struct TinyEmbedder;

    impl TextEmbeddingBackend for TinyEmbedder {
        fn embed_text(&self, text: &str) -> Result<DenseVector> {
            let has_rust = text.contains("rust") || text.contains("cargo");
            DenseVector::new(if has_rust { [1.0, 0.0] } else { [0.0, 1.0] })
        }

        fn metadata(&self) -> TextEmbeddingMetadata {
            TextEmbeddingMetadata {
                backend: TextEmbeddingBackendKind::Custom,
                provenance: AnnotationProvenance::Imported,
                model_name: Some("tiny".to_string()),
                dimensions: Some(2),
            }
        }
    }

    #[test]
    fn generic_embedding_index_supports_trait_backends() {
        let mut index = EmbeddingSearchIndex::new(TinyEmbedder);
        index.add_document("rust", "rust cargo").unwrap();
        index.add_document("fruit", "orange banana").unwrap();
        assert!(index.add_document("rust", "duplicate").is_err());

        let results = index.search("cargo", 1).unwrap();
        assert_eq!(results[0].id, "rust");
    }

    #[test]
    fn generic_embedding_index_adds_text_segments_with_generated_ids() {
        let mut index = EmbeddingSearchIndex::new(TinyEmbedder);
        let rust_segment = TextSegment {
            segment_index: 4,
            timestamp: None,
            text: "rust cargo segment",
            language: Some("en"),
            is_final: true,
        };
        let fruit_segment = TextSegment {
            segment_index: 5,
            timestamp: None,
            text: "orange banana segment",
            language: Some("en"),
            is_final: true,
        };
        index.add_text_segment("subs", &rust_segment).unwrap();
        index.add_text_segment("subs", &fruit_segment).unwrap();

        let results = index.search("cargo", 1).unwrap();
        assert_eq!(results[0].id, "subs:4");
        assert!(matches!(
            index.add_text_segment("subs", &rust_segment),
            Err(DetectError::InvalidArgument(message))
                if message.contains("document id `subs:4` already exists")
        ));
        assert!(matches!(
            index.add_text_segment(" ", &rust_segment),
            Err(DetectError::InvalidArgument(message)) if message == "stream id must not be empty"
        ));
    }

    #[test]
    fn semantic_matches_include_backend_metadata() {
        let mut index = EmbeddingSearchIndex::new(TinyEmbedder);
        index.add_document("rust", "rust cargo").unwrap();

        let results = index.search("cargo", 1).unwrap();
        assert_eq!(
            results[0].metadata.backend,
            TextEmbeddingBackendKind::Custom
        );
        assert_eq!(
            results[0].metadata.provenance,
            AnnotationProvenance::Imported
        );
        assert_eq!(results[0].metadata.model_name.as_deref(), Some("tiny"));

        let hashed = HashedFixtureEmbedder::default().metadata();
        assert_eq!(hashed.backend, TextEmbeddingBackendKind::HashedFixture);
        assert_eq!(hashed.provenance, AnnotationProvenance::RuleBased);
        assert_eq!(
            hashed.dimensions,
            Some(TextEmbeddingConfig::default().dimensions)
        );
    }
}

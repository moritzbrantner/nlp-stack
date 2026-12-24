//! Deterministic test fixtures. Nothing here is a semantic embedding model.
//!
//! [`HashedFixtureEmbedder`] hashes term counts into a fixed number of buckets. It is
//! stable and dependency-free, which makes it useful for tests that need
//! reproducible vectors, but its similarities are lexical overlap, not meaning.
//! Production callers must supply a real [`TextEmbeddingBackend`].

use std::collections::{BTreeMap, BTreeSet};

use math_sparse_data::SparseVector;
use text_core::{segment_document_id, AnnotationProvenance, Result, TextDocument, TextSegment};
use text_lexical::{term_counts, CorpusOptions, TfIdfCorpus};
use vector_analysis_index::{SearchConfig, VectorRecord, VectorSearchIndex};

use crate::{
    invalid_argument, search_index::validate_stream_id, DenseVector, SemanticMatch,
    SentenceEmbedder, TextEmbeddingBackend, TextEmbeddingBackendKind, TextEmbeddingConfig,
    TextEmbeddingMetadata,
};

#[derive(Debug, Clone, Default, PartialEq)]
/// Deterministic feature-hashing embedder for tests and fixtures.
///
/// Not a semantic model: it hashes term counts into buckets. Never use it as a
/// production default.
pub struct HashedFixtureEmbedder {
    /// The config value.
    pub config: TextEmbeddingConfig,
    /// The corpus options value.
    pub corpus_options: CorpusOptions,
}

impl HashedFixtureEmbedder {
    /// Creates a new value.
    pub fn new(config: TextEmbeddingConfig, corpus_options: CorpusOptions) -> Result<Self> {
        if config.dimensions == 0 {
            return Err(invalid_argument(
                "text embedding dimensions must be greater than zero",
            ));
        }
        Ok(Self {
            config,
            corpus_options,
        })
    }

    /// Returns embed text.
    pub fn embed_text(&self, text: &str) -> Result<DenseVector> {
        self.embed_text_with_corpus(text, None)
    }

    /// Returns embed document.
    pub fn embed_document(&self, document: &TextDocument<'_>) -> Result<DenseVector> {
        self.embed_text(document.text)
    }

    /// Returns embed text with corpus.
    pub fn embed_text_with_corpus(
        &self,
        text: &str,
        corpus: Option<&TfIdfCorpus>,
    ) -> Result<DenseVector> {
        let counts = term_counts(text, &self.corpus_options);
        self.embed_counts(&counts, corpus)
    }

    /// Returns embed counts.
    pub fn embed_counts(
        &self,
        counts: &BTreeMap<String, usize>,
        corpus: Option<&TfIdfCorpus>,
    ) -> Result<DenseVector> {
        if counts.is_empty() {
            return Err(invalid_argument("text must contain at least one term"));
        }
        let mut values = vec![0.0; self.config.dimensions];
        for (term, count) in counts {
            let hash = stable_hash(term.as_bytes());
            let index = hash as usize % self.config.dimensions;
            let sign = if hash & 1 == 0 { 1.0 } else { -1.0 };
            let idf = if self.config.use_idf {
                corpus
                    .map(|corpus| corpus.inverse_document_frequency(term))
                    .unwrap_or(1.0)
            } else {
                1.0
            };
            values[index] += sign * (*count as f32).ln_1p() * idf;
        }
        DenseVector::new(values)?.l2_normalized()
    }

    /// Returns embed text sparse.
    pub fn embed_text_sparse(
        &self,
        text: &str,
        corpus: Option<&TfIdfCorpus>,
    ) -> Result<SparseVector> {
        let counts = term_counts(text, &self.corpus_options);
        self.embed_counts_sparse(&counts, corpus)
    }

    /// Returns embed counts sparse.
    pub fn embed_counts_sparse(
        &self,
        counts: &BTreeMap<String, usize>,
        corpus: Option<&TfIdfCorpus>,
    ) -> Result<SparseVector> {
        if counts.is_empty() {
            return Err(invalid_argument("text must contain at least one term"));
        }
        let mut buckets = BTreeMap::<usize, f32>::new();
        for (term, count) in counts {
            let hash = stable_hash(term.as_bytes());
            let index = hash as usize % self.config.dimensions;
            let sign = if hash & 1 == 0 { 1.0 } else { -1.0 };
            let idf = if self.config.use_idf {
                corpus
                    .map(|corpus| corpus.inverse_document_frequency(term))
                    .unwrap_or(1.0)
            } else {
                1.0
            };
            *buckets.entry(index).or_insert(0.0) += sign * (*count as f32).ln_1p() * idf;
        }
        SparseVector::new(
            self.config.dimensions,
            buckets.keys().copied().collect(),
            buckets.values().copied().collect(),
        )?
        .canonicalized()?
        .normalize_l2()
    }
}

impl TextEmbeddingBackend for HashedFixtureEmbedder {
    fn embed_text(&self, text: &str) -> Result<DenseVector> {
        HashedFixtureEmbedder::embed_text(self, text)
    }

    fn embed_document(&self, document: &TextDocument<'_>) -> Result<DenseVector> {
        HashedFixtureEmbedder::embed_document(self, document)
    }

    fn metadata(&self) -> TextEmbeddingMetadata {
        TextEmbeddingMetadata {
            backend: TextEmbeddingBackendKind::HashedFixture,
            provenance: AnnotationProvenance::RuleBased,
            model_name: Some("hashed-fixture-embedder".to_string()),
            dimensions: Some(self.config.dimensions),
        }
    }
}

impl SentenceEmbedder for HashedFixtureEmbedder {}

#[derive(Debug, Clone, PartialEq)]
/// TF-IDF index over [`HashedFixtureEmbedder`] vectors, for tests and fixtures.
pub struct HashedFixtureTextIndex {
    embedder: HashedFixtureEmbedder,
    corpus: TfIdfCorpus,
    pub(crate) vectors: VectorSearchIndex,
}

impl HashedFixtureTextIndex {
    /// Creates a new value.
    pub fn new(embedder: HashedFixtureEmbedder) -> Self {
        Self {
            corpus: TfIdfCorpus::new(embedder.corpus_options.clone()),
            embedder,
            vectors: VectorSearchIndex::new(),
        }
    }

    /// Builds this value from documents.
    pub fn from_documents<'a, I>(embedder: HashedFixtureEmbedder, documents: I) -> Result<Self>
    where
        I: IntoIterator<Item = TextDocument<'a>>,
    {
        let mut index = Self::new(embedder);
        index.add_documents(documents)?;
        Ok(index)
    }

    /// Returns embedder.
    pub fn embedder(&self) -> &HashedFixtureEmbedder {
        &self.embedder
    }

    /// Returns corpus.
    pub fn corpus(&self) -> &TfIdfCorpus {
        &self.corpus
    }

    /// Returns backend metadata.
    pub fn backend_metadata(&self) -> TextEmbeddingMetadata {
        self.embedder.metadata()
    }

    /// Adds add document to this value.
    pub fn add_document(&mut self, id: impl Into<String>, text: &str) -> Result<()> {
        let id = id.into();
        self.corpus.add_document(id.clone(), text)?;
        if self.embedder.config.use_idf {
            self.rebuild_vectors()
        } else {
            let vector = self
                .embedder
                .embed_text_with_corpus(text, Some(&self.corpus))?;
            self.vectors.add(VectorRecord::new(id, vector))
        }
    }

    /// Adds add text document to this value.
    pub fn add_text_document(&mut self, document: &TextDocument<'_>) -> Result<()> {
        self.add_document(document.id, document.text)
    }

    /// Adds add documents to this value.
    pub fn add_documents<'a, I>(&mut self, documents: I) -> Result<()>
    where
        I: IntoIterator<Item = TextDocument<'a>>,
    {
        let documents = documents
            .into_iter()
            .map(|document| (document.id.to_string(), document.text.to_string()))
            .collect::<Vec<_>>();
        self.validate_new_document_ids(documents.iter().map(|(id, _)| id.as_str()))?;

        for (id, text) in &documents {
            self.corpus.add_document(id.clone(), text)?;
        }
        if self.embedder.config.use_idf {
            self.rebuild_vectors()
        } else {
            for (id, text) in documents {
                let vector = self
                    .embedder
                    .embed_text_with_corpus(&text, Some(&self.corpus))?;
                self.vectors.add(VectorRecord::new(id, vector))?;
            }
            Ok(())
        }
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
        let query = self
            .embedder
            .embed_text_with_corpus(query, Some(&self.corpus))?;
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

    fn rebuild_vectors(&mut self) -> Result<()> {
        let mut vectors = VectorSearchIndex::new();
        for document in self.corpus.documents() {
            let vector = self
                .embedder
                .embed_counts(&document.term_counts, Some(&self.corpus))?;
            vectors.add(VectorRecord::new(document.id.clone(), vector))?;
        }
        self.vectors = vectors;
        Ok(())
    }

    fn validate_new_document_ids<'a>(&self, ids: impl IntoIterator<Item = &'a str>) -> Result<()> {
        let mut seen = BTreeSet::new();
        for id in ids {
            if id.trim().is_empty() {
                return Err(invalid_argument("document id must not be empty"));
            }
            if self.corpus.document(id).is_some() || !seen.insert(id.to_string()) {
                return Err(invalid_argument(format!(
                    "document id `{id}` already exists"
                )));
            }
        }
        Ok(())
    }
}

fn stable_hash(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use text_core::DetectError;

    #[test]
    fn validates_embedding_configuration_and_input() {
        assert!(HashedFixtureEmbedder::new(
            TextEmbeddingConfig {
                dimensions: 0,
                use_idf: false,
            },
            CorpusOptions::default(),
        )
        .is_err());

        let embedder = HashedFixtureEmbedder::new(
            TextEmbeddingConfig {
                dimensions: 8,
                use_idf: false,
            },
            CorpusOptions::default(),
        )
        .unwrap();

        assert_eq!(embedder.embed_text("rust rust").unwrap().dimensions(), 8);
        assert!(embedder.embed_text("... !!!").is_err());
    }

    #[test]
    fn searches_semantic_index() {
        let mut index = HashedFixtureTextIndex::new(HashedFixtureEmbedder::default());
        index
            .add_document("rust", "rust cargo crates ownership")
            .unwrap();
        index
            .add_document("fruit", "oranges bananas apples")
            .unwrap();

        let results = index.search("cargo package", 1).unwrap();
        assert_eq!(results[0].id, "rust");
    }

    #[test]
    fn rejects_duplicate_documents_before_vector_insert() {
        let mut index = HashedFixtureTextIndex::new(HashedFixtureEmbedder::default());
        index.add_document("rust", "rust cargo crates").unwrap();

        assert!(index.add_document("rust", "new text").is_err());
        assert_eq!(index.corpus().len(), 1);
        assert_eq!(index.search("cargo", 1).unwrap()[0].id, "rust");
    }

    #[test]
    fn idf_weighted_index_rebuilds_vectors_after_insert() {
        let embedder = HashedFixtureEmbedder::new(
            TextEmbeddingConfig {
                dimensions: 64,
                use_idf: true,
            },
            CorpusOptions::default(),
        )
        .unwrap();
        let mut index = HashedFixtureTextIndex::new(embedder);
        index.add_document("rust", "rust cargo crates").unwrap();
        index.add_document("fruit", "orange banana apple").unwrap();

        let results = index.search("cargo", 2).unwrap();
        assert_eq!(results[0].id, "rust");
    }

    #[test]
    fn idf_weighted_batch_ingestion_rebuilds_vectors_once_after_corpus_update() {
        let embedder = HashedFixtureEmbedder::new(
            TextEmbeddingConfig {
                dimensions: 64,
                use_idf: true,
            },
            CorpusOptions::default(),
        )
        .unwrap();
        let documents = [
            TextDocument::new("rust", "rust cargo crates"),
            TextDocument::new("fruit", "orange banana apple"),
            TextDocument::new("search", "semantic retrieval search"),
        ];

        let index = HashedFixtureTextIndex::from_documents(embedder, documents).unwrap();

        assert_eq!(index.corpus().len(), 3);
        assert_eq!(index.vectors.records().len(), 3);
        assert_eq!(index.search("cargo", 1).unwrap()[0].id, "rust");
    }

    #[test]
    fn semantic_index_adds_text_segments_with_generated_ids() {
        let mut index = HashedFixtureTextIndex::new(HashedFixtureEmbedder::default());
        let first = TextSegment {
            segment_index: 0,
            timestamp: None,
            text: "rust cargo crates",
            language: Some("en"),
            is_final: true,
        };
        let second = TextSegment {
            segment_index: 1,
            timestamp: None,
            text: "banana citrus apple",
            language: Some("en"),
            is_final: true,
        };
        index.add_text_segment("subs", &first).unwrap();
        index.add_text_segment("subs", &second).unwrap();

        assert_eq!(index.corpus().documents()[0].id, "subs:0");
        assert_eq!(index.corpus().documents()[1].id, "subs:1");
        assert_eq!(index.search("cargo", 1).unwrap()[0].id, "subs:0");
        assert!(matches!(
            index.add_text_segment("", &first),
            Err(DetectError::InvalidArgument(message)) if message == "stream id must not be empty"
        ));
    }

    #[test]
    fn stream_segment_document_constructor_matches_corpus_and_semantic_ids() {
        let segment = TextSegment {
            segment_index: 9,
            timestamp: None,
            text: "rust cargo segment",
            language: Some("en"),
            is_final: true,
        };
        let document = TextDocument::from_stream_segment("subs", &segment);
        let mut corpus = TfIdfCorpus::default();
        corpus.add_text_segment("subs", &segment).unwrap();
        let mut semantic = HashedFixtureTextIndex::new(HashedFixtureEmbedder::default());
        semantic.add_text_segment("subs", &segment).unwrap();

        assert_eq!(document.id, "subs:9");
        assert_eq!(corpus.documents()[0].id, document.id);
        assert_eq!(semantic.corpus().documents()[0].id, document.id);
    }

    #[test]
    fn hashed_embedder_implements_embedding_backend() {
        fn embed_with_trait(backend: &dyn TextEmbeddingBackend, text: &str) -> Result<DenseVector> {
            backend.embed_text(text)
        }

        let embedder = HashedFixtureEmbedder::default();
        let direct = embedder.embed_text("rust cargo").unwrap();
        let via_trait = embed_with_trait(&embedder, "rust cargo").unwrap();
        assert_eq!(direct, via_trait);
    }

    #[test]
    fn hashed_embedder_can_emit_sparse_vectors() {
        let embedder = HashedFixtureEmbedder::default();
        let sparse = embedder
            .embed_text_sparse("rust cargo crates", None)
            .unwrap();
        assert_eq!(sparse.dimensions(), embedder.config.dimensions);
        assert!(sparse.nnz() > 0);
    }

    #[test]
    fn hashed_embedder_is_stable_and_normalized() {
        let embedder = HashedFixtureEmbedder::default();
        let left = embedder.embed_text("rust cargo crates").unwrap();
        let right = embedder.embed_text("rust cargo crates").unwrap();

        assert_eq!(left, right);
        assert!((vector_analysis_core::l2_norm(left.as_slice()).unwrap() - 1.0).abs() < 1.0e-6);
    }
}

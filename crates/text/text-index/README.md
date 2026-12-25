# moritzbrantner-text-index

Durable local text indexing and hybrid search for the text package family.

This crate owns the long-term text index boundary: deterministic chunking,
generic ingestion from text contracts and `TextCorpus`, in-memory indexing,
SQLite-backed persistence behind the `sqlite` feature, lexical/semantic/hybrid
search, metadata filters, semantic facets, and analysis attachment persistence.
The default build is deterministic and no-network. There is no default
embedding backend: semantic and hybrid search need an index built with a real
embedder (`TextIndex::with_store`). A lexical-only index
(`TextIndex::lexical_only`, `MemoryTextIndex::lexical_memory`) stores no vectors
and rejects semantic and hybrid queries with
`TextIndexError::EmbeddingModelRequired`.

Default package-surface operations stay memory-backed and side-effect free.
CLI/server callers may request SQLite explicitly with a path and `commit: true`;
WASM/default builds report SQLite as unsupported instead of pretending to
persist.

## Highlights

- Durable text index boundary for text package consumers.
- Deterministic chunking and ingestion from text contracts and `TextCorpus`.
- Memory-backed default package-surface operations that do not write artifacts.
- Optional SQLite persistence behind the `sqlite` feature.
- Lexical (BM25) search without any model; semantic and hybrid search with a
  caller-supplied embedding model.
- Opt-in bounded fuzzy lexical search for typo-tolerant package-surface queries.

## Stable contract

The stable surface includes `IndexDocument`, `IndexQuery`, `TextIndex`, store
abstractions, mutation and search reports, snapshot planning, and runtime
package-surface request and response behavior. Package-surface operations
preserve the structured `title`, `message`, `summary`, and `result` response
shape across library, CLI, server, WASM, and app adapters.

Fuzzy search is currently an opt-in `index.search` package-surface extension to
the serialized query object rather than a change to the core `IndexQuery`
library type. This keeps the first typo-tolerance slice isolated while its
ranking behavior is evaluated by browser consumers.

## Quality and limits

Default package-surface operations are memory-backed and side-effect free.
SQLite writes require an explicit `backend: "sqlite"`, `path`, and
`commit: true`. WASM and default builds report SQLite as unsupported instead of
pretending persistence is available. The package surface cannot load an
embedding model. Semantic and hybrid `index.search` requests therefore take
caller-computed vectors in `importedEmbeddings` (a `passage` vector for every
chunk text, a `query` vector for the query text) plus `embeddingModel`
provenance; without them they fail with a `missing_dependency` error. Vectors are
keyed by exact chunk text, so `chunkingStrategy: "paragraph"` (whole
paragraphs) is the easiest strategy to embed for. In Rust, pass a real backend
such as `text_embeddings::load_embedding_preset` to `TextIndex::with_store`.

Fuzzy search currently applies only to lexical mode. It uses Unicode-aware
bounded Damerau-Levenshtein expansion and caps query terms, vocabulary size,
edit distance, candidate expansions per term, and total query variants. Exact
required phrases and ordinary index filters continue to be enforced by the
normal `TextIndex::search` path for every expanded query variant. Expansion and
result tie-breaking are deterministic for the same corpus, query, and options.

## Example

```rust,no_run
use text_index::{IndexDocument, IndexQuery, MemoryTextIndex};

let mut index = MemoryTextIndex::lexical_memory();
let documents = vec![
    IndexDocument::new("doc-1", "Rust package surfaces expose stable adapters."),
    IndexDocument::new("doc-2", "Durable text indexes support hybrid search."),
];

index.upsert_documents(&documents)?;
let results = index.search(&IndexQuery::lexical("hybrid search", 5))?;

assert_eq!(results[0].document_id, "doc-2");
# Ok::<(), text_index::TextIndexError>(())
```

Required phrases can be attached to a query when the caller needs exact passage
constraints after scoring:

```rust,no_run
use text_index::{IndexDocument, IndexQuery, MemoryTextIndex};

let mut index = MemoryTextIndex::lexical_memory();
index.upsert_documents(&[
    IndexDocument::new("doc-1", "Climate policy needs public funding."),
    IndexDocument::new("doc-2", "Climate policy mentions funding separately."),
])?;

let mut query = IndexQuery::lexical("climate policy public funding", 5);
query.required_phrases = vec!["public funding".to_string()];

let results = index.search(&query)?;
assert_eq!(results[0].matched_phrases, vec!["public funding"]);
# Ok::<(), text_index::TextIndexError>(())
```

At the package surface, a lexical query may additionally include a `fuzzy`
object. Defaults are one edit, three term expansions, sixteen query variants,
and a 20,000-term vocabulary ceiling. Fuzzy results add `fuzzyMatches`
diagnostics describing the correction that produced the winning score.

## Package surface

- Primary workflow: `index.search` builds or opens the requested backend and
  searches it. `query.mode` is required (there is no default); `hybrid` and
  `semantic` need `importedEmbeddings` and otherwise fail with
  `missing_dependency`.
- `index.search` optionally accepts bounded fuzzy settings inside its query
  object when `mode` is `lexical`.
- Workflow operations: `index.build`, `index.addDocuments`, `index.search`, and
  `index.snapshotPlan`.
- Debug and inspection operations: `describe`, `index.open`, and
  `index.inspect`.
- Runtime support: pure Rust defaults are available through library, CLI,
  server, WASM, and app package surfaces.
- Default package-surface requests use an in-memory backend. Durable writes are
  explicit and require SQLite support plus `commit: true`.

## Related crates

- `moritzbrantner-text-core`
- `moritzbrantner-text-lexical`
- `moritzbrantner-text-embeddings`
- `moritzbrantner-text-retrieval`

## Query work bounds

A lexical query reads zero stored vectors, even when vector storage is
unavailable. Semantic and hybrid queries read the vector store once. For V
stored vectors of width D that materializes V × D scalars. The temporary
search index takes ownership of those vectors. It still builds an exact index
per request.

Fuzzy expansion shares one chunk snapshot and at most one fallback BM25
corpus across all variants. Each variant still performs a lexical search.
The memory store retains its BM25 corpus across sequential requests until
a write invalidates it. Concurrent cold readers can each prepare a corpus
before one is installed. SQLite with FTS5 uses its own lexical candidates.
Each request reads fresh chunk data because stores may change independently.
No snapshot or derived corpus is serialized. BM25 construction retains one
additional ordered ID set to avoid pairwise duplicate checks during ingestion.

Each pass filters before truncation and orders by score, normalized semantic
score and chunk ID. Required phrases may admit zero-score hits, so those
requests inspect every chunk. For A admitted candidates and a pass limit K,
at most min(A, K) owned results, snippets and explanations are built. Fuzzy
passes use the candidate limit widened to at least the requested result count
before merging corrections. The final response is limited to the requested K.

Run `cargo test --locked -p moenarch-text-index --features sqlite --lib surface::fuzzy`.
The counters measure logical operations in synchronous tests. They exclude
allocator internals, database pages, lower-level kernel work and elapsed time.

| Variable | Cases | Checked behavior |
| --- | --- | --- |
| Chunks and fuzzy variants | 8, 32, 128 chunks × 1, 2, 4 variants | One snapshot per request, no repeat memory build until removal or replacement |
| Vector count | 0, 1, 8, 24 at 24 chunks | Lexical independence and semantic coverage |
| Width and output limit | 16, 128, 512 dimensions × 1, 3, 32 results | Scalar reads, stable ties, filtering and owned results |
| Unavailable vectors | Failing store and corrupt SQLite blobs | Lexical success and explicit semantic errors |

Extend the fixture series in `src/surface/fuzzy/query_work.rs` to cover
another shape. Keep output assertions alongside the counters.

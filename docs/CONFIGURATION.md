# Configuration

Every library takes its configuration as typed values from the caller. Environment variables are read only where this table says so. A new variable starts with the name of the capability that reads it.

## Libraries

| Variable | Default | Effect |
| --- | --- | --- |
| `TEXT_EMBEDDINGS_MODEL_DIR` | `.model-runtime` | Bundle root in `EmbeddingPresetLoadOptions::default()` |
| `TEXT_CLASSIFICATION_MODEL_DIR` | `.model-runtime` | Bundle root in `NliPresetLoadOptions::default()` |
| `TEXT_EMBEDDINGS_ONNX_TIMING` | off | Logs ONNX model loading and inference to stderr; empty, `0` and `false` mean off |
| `NLP_STANZA_URL` | `http://127.0.0.1:8765` | Stanza sidecar used by `StanzaSidecar::from_env()` and `evaluation/backends/stanza_sidecar.py` |
| `ORT_DYLIB_PATH` | system lookup | ONNX Runtime shared library, read by `moenarch-runtime-onnx` |

`TextClassificationExecutionContext`, `QuestionAnsweringExecutionContext` and the options of `text-linguistics` read no variable: the caller passes the bundle directory, and the default is `.model-runtime` in the working directory.

## Servers

Every `text-*-server` and `nlp-package-registry-server` binds `127.0.0.1:3000` by default. `--addr <host:port>` changes it; `text-index-server` takes the address as its first argument instead.

The Stanza sidecar reads `NLP_STANZA_PORT` and `NLP_STANZA_MODEL_DIR`; its options are in [its README](../sidecars/stanza/README.md).

## Opt-in tests and evaluation

| Variable | Effect |
| --- | --- |
| `TEXT_LINGUISTICS_MODEL_DIR` | Bundle root of the external `text-linguistics` tests (default `.model-runtime`) |
| `UD_TREEBANK_DIR` | Universal Dependencies 2.17 test splits |
| `NLP_STANZA_RECORD` | Rewrites the recorded Stanza fixtures from a live sidecar |
| `NLP_STACK_OLD_ORT_DYLIB` | An ONNX Runtime older than 1.24 for the version-error tests |
| `TEXT_EMBEDDINGS_EVAL_PRESET`, `NLP_EVAL_OUTPUT_DIR` | Preset and report directory of the embedding evaluation |
| `NLP_GOLD_DIR` | Gold corpora (default `.test-corpora/gold`) |
| `NLP_EVAL_ARTIFACT_DIR`, `NLP_EVAL_MIN_BOUNDARY_F1` | Report directory and minimum score of `scripts/check-nlp-evaluation.sh` |

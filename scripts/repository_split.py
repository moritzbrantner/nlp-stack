#!/usr/bin/env python3
"""Shared helpers for the nlp-stack ownership and release validators."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNERSHIP_PATH = ROOT / "docs/repository-split/package-ownership.json"
RELEASE_PLAN_PATH = ROOT / "docs/repository-split/release-plan.json"
SOURCE_REPOSITORY = "moritzbrantner/rust-packages"
DESTINATION_REPOSITORY = "moritzbrantner/nlp-stack"
PHASE_A_BASELINE = "d032ad2890c1df3c6a5b9eff024562f00d017fce"
EXTRACTION_SHA = "b8b29cf8db0b86ed1b133a18155adf24992f9483"
SOURCE_OWNERSHIP_RECORDS_SHA256 = (
    "0693b1cb2aed72e91a1612acc9a311ed9e3f77970e769cdb3ab5fce932c49f93"
)
SOURCE_PACKAGE_COUNT = 79
CARGO_PACKAGE_COUNT = 52
BUN_PACKAGE_COUNT = 26

# Caret ranges let Cargo unify one foundation version across consumers
# (owner decision 2026-12-01); Cargo.lock pins the exact build.
FOUNDATION_DEPENDENCIES = {
    "moenarch-data-inversion-core": "^0.2",
    "moenarch-math-sparse-data": "^0.2.1",
    "moenarch-media-core": "^0.2",
    "moenarch-model-runtime": "^0.2",
    "moenarch-runtime-core": "^0.2",
    # 0.1.2 is the first release on ort 2.0.0-rc.15 (typed runtime errors, #176).
    "moenarch-runtime-onnx": "^0.1.2",
    # 0.2.1 is the first release with `vector_analysis_index::hnsw` (#207).
    "moenarch-vector-analysis-core": "^0.2.1",
    "moenarch-vector-analysis-index": "^0.2.1",
}


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def cargo_metadata(root: Path = ROOT) -> dict:
    completed = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def inside_root(root: Path, value: str, base: Path | None = None) -> Path | None:
    root = root.resolve()
    candidate = ((base or root) / value).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return candidate


def ownership_records(document: dict) -> list[dict]:
    records = document.get("packages", [])
    return records if isinstance(records, list) else []


def retired_ownership_records(document: dict) -> list[dict]:
    """Records of packages deliberately removed after extraction, minus their retirement note."""
    records = document.get("retired_packages", [])
    if not isinstance(records, list):
        return []
    return [
        {key: value for key, value in record.items() if key != "retirement"}
        for record in records
        if isinstance(record, dict)
    ]


def ownership_records_sha256(document: dict) -> str:
    records = sorted(
        (
            record
            for record in ownership_records(document) + retired_ownership_records(document)
            if record.get("provenance", {}).get("kind") != "destination-authored"
        ),
        key=lambda record: str(record.get("current_package_name")),
    )
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()

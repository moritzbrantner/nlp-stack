"""The Stanza version is pinned in several files that must move together.

A dependency bump of only ``pyproject.toml``/``uv.lock`` leaves a sidecar that
reports healthy but refuses every analysis, so drift fails here instead.
"""

from __future__ import annotations

import json
import re
import tomllib
import unittest
from pathlib import Path

SIDECAR = Path(__file__).resolve().parent.parent
ROOT = SIDECAR.parent.parent
LINGUISTICS = ROOT / "crates" / "text" / "text-linguistics"


def pyproject_pin() -> str:
    pyproject = tomllib.loads((SIDECAR / "pyproject.toml").read_text(encoding="utf-8"))
    for requirement in pyproject["project"]["dependencies"]:
        if match := re.fullmatch(r"stanza==(\S+)", requirement.strip()):
            return match.group(1)
    raise AssertionError("pyproject.toml has no exact stanza== pin")


def uv_lock_version() -> str:
    lock = tomllib.loads((SIDECAR / "uv.lock").read_text(encoding="utf-8"))
    return next(package["version"] for package in lock["package"] if package["name"] == "stanza")


def rust_version() -> str:
    source = (LINGUISTICS / "src" / "stanza.rs").read_text(encoding="utf-8")
    return re.search(r'pub const STANZA_VERSION: &str = "([^"]+)";', source).group(1)


class StanzaPinsTest(unittest.TestCase):
    def test_every_stanza_pin_names_the_same_release(self):
        models_lock = json.loads((SIDECAR / "models.lock.json").read_text(encoding="utf-8"))
        version = models_lock["stanza_version"]
        pins = {
            "pyproject.toml": pyproject_pin(),
            "uv.lock": uv_lock_version(),
            "text_linguistics::STANZA_VERSION": rust_version(),
        }
        for fixture in sorted((LINGUISTICS / "tests" / "fixtures" / "stanza").glob("*.json")):
            pins[fixture.name] = json.loads(fixture.read_text(encoding="utf-8"))["stanza_version"]
        drift = {source: pinned for source, pinned in pins.items() if pinned != version}
        self.assertEqual(
            drift,
            {},
            f"models.lock.json pins Stanza {version}; move all pins together "
            "(see sidecars/stanza/README.md and tools/lock_models.py)",
        )

    def test_resources_file_matches_the_resources_version(self):
        models_lock = json.loads((SIDECAR / "models.lock.json").read_text(encoding="utf-8"))
        resources_version = models_lock["resources_version"]
        self.assertTrue(models_lock["resources"]["url"].endswith(f"/resources_{resources_version}.json"))


if __name__ == "__main__":
    unittest.main()

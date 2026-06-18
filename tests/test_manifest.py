from __future__ import annotations

import json
from pathlib import Path

from canary_eval.manifest import build_manifest, write_manifest


def test_manifest_records_reproducibility_without_credentials(tmp_path: Path) -> None:
    manifest = build_manifest(
        run_id="pilot-1",
        profile="pilot",
        models=("model-a", "model-b"),
        request_reservation=900,
    )

    path = write_manifest(manifest, tmp_path / "manifest.json")
    payload = json.loads(path.read_text())

    assert payload["models"] == ["model-a", "model-b"]
    assert payload["request_reservation"] == 900
    assert payload["python_version"].startswith("3.12")
    assert "inspect-ai" in payload["packages"]
    assert payload["parameters"]["temperature"] == {
        "value": 0,
        "only_when_supported": True,
    }
    assert "api_key" not in path.read_text().lower()

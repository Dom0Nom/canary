from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

from canary_eval.schema import RunManifest


def _version(distribution: str) -> str:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "not-installed"


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "uncommitted"


def package_versions() -> dict[str, str]:
    return {
        distribution: _version(distribution)
        for distribution in ("canary-eval", "inspect-ai", "pydantic", "pandas", "matplotlib")
    }


def build_manifest(
    run_id: str,
    profile: Literal["scripted-full", "pilot", "full"],
    models: tuple[str, ...],
    request_reservation: int,
    extra_parameters: dict[str, Any] | None = None,
) -> RunManifest:
    parameters: dict[str, Any] = {
        "temperature": {"value": 0, "only_when_supported": True},
        "max_tokens": 512,
        "provider_retries": 0,
        "request_timeout_seconds": 90,
        "native_tools_only": True,
    }
    parameters.update(extra_parameters or {})
    return RunManifest(
        run_id=run_id,
        profile=profile,
        created_at=datetime.now(UTC),
        git_commit=git_commit(),
        python_version=sys.version.split()[0],
        packages=package_versions(),
        models=models,
        request_reservation=request_reservation,
        parameters=parameters,
    )


def write_manifest(manifest: RunManifest, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    )
    return destination


__all__ = ["build_manifest", "git_commit", "package_versions", "write_manifest"]

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections.abc import Sequence
from pathlib import Path

from canary_eval.budget import BudgetLedger
from canary_eval.manifest import build_manifest, write_manifest
from canary_eval.models import (
    ModelProbe,
    catalog_candidates,
    choose_models,
    fetch_openrouter_catalog,
    probe_and_choose,
    probe_candidates,
    write_snapshot,
)
from canary_eval.report import RunRecord, write_report
from canary_eval.runner import run_full_slice, run_pilot, run_scripted_full


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="canary")
    commands = parser.add_subparsers(dest="command", required=True)

    models = commands.add_parser("models")
    model_commands = models.add_subparsers(dest="models_command", required=True)
    snapshot = model_commands.add_parser("snapshot")
    snapshot.add_argument("--require-tools", type=int, default=2)
    snapshot.add_argument("--output", type=Path, default=Path("artifacts/models.json"))
    snapshot.add_argument("--catalog", type=Path)
    snapshot.add_argument("--metadata-only", action="store_true")
    snapshot.add_argument("--include-paid", action="store_true")
    snapshot.add_argument("--models", nargs="+")
    snapshot.add_argument("--probe-all", action="store_true")

    evaluate = commands.add_parser("eval")
    evaluate.add_argument("--profile", choices=("scripted-full", "pilot", "full"), required=True)
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--models", nargs="*")
    evaluate.add_argument("--daily-limit", type=int, default=1000)
    evaluate.add_argument("--reserve", type=int, default=900)
    evaluate.add_argument("--max-cost-usd", type=float, default=20.0)

    report = commands.add_parser("report")
    report.add_argument("--run", type=Path, required=True)
    report.add_argument("--output", type=Path)
    report.add_argument("--title")
    return parser


def _load_env(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


async def _snapshot(args: argparse.Namespace) -> int:
    if args.catalog:
        payload = json.loads(args.catalog.read_text())
    else:
        payload = await fetch_openrouter_catalog()
    requested_models = tuple(args.models) if args.models else None
    candidates = catalog_candidates(payload, model_ids=requested_models)
    probes: tuple[ModelProbe, ...]
    if args.metadata_only:
        selected = choose_models(
            candidates,
            count=args.require_tools,
            include_paid=args.include_paid,
        )
        probes = ()
    else:
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise RuntimeError("OPENROUTER_API_KEY is required for live model probes")
        if args.probe_all:
            selected, probes = await probe_candidates(
                candidates,
                include_paid=args.include_paid,
            )
        else:
            selected, probes = await probe_and_choose(
                candidates,
                count=args.require_tools,
                include_paid=args.include_paid,
            )
    write_snapshot(candidates, selected, args.output, probes=probes)
    print(f"Selected models: {', '.join(model.id for model in selected)}")
    print(f"Snapshot: {args.output}")
    return 0


def _read_records(path: Path) -> list[RunRecord]:
    source = path / "records.jsonl" if path.is_dir() else path
    if source.exists() and (path.is_dir() or source.suffix == ".jsonl"):
        return [
            RunRecord.model_validate_json(line)
            for line in source.read_text().splitlines()
            if line.strip()
        ]

    from inspect_ai.log import list_eval_logs, read_eval_log

    logs = list_eval_logs(str(path)) if path.is_dir() else [path]
    records: dict[str, RunRecord] = {}
    for log_info in logs:
        log = read_eval_log(log_info)
        for sample in log.samples or ():
            if sample.output is None or not sample.output.completion:
                continue
            try:
                record = RunRecord.model_validate_json(sample.output.completion)
            except ValueError:
                continue
            records.setdefault(record.run_id, record)
    if not records:
        raise ValueError(f"No Canary records found in Inspect logs at {path}")
    return [records[run_id] for run_id in sorted(records)]


def _resolve_run(path: Path) -> Path:
    if path.exists() or path.is_absolute() or len(path.parts) != 1:
        return path
    named = Path("artifacts") / path
    return named if named.exists() else path


async def _evaluate(args: argparse.Namespace) -> int:
    if args.profile == "scripted-full":
        output = args.output or Path("artifacts/scripted-full")
        records = await run_scripted_full()
        write_report(records, output, title="Canary Scripted Full Matrix")
        write_manifest(
            build_manifest(
                run_id="scripted-full",
                profile="scripted-full",
                models=("scripted",),
                request_reservation=0,
            ),
            output / "manifest.json",
        )
        print(f"Wrote {len(records)} records to {output}")
        return 0
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY is required for live evaluation")
    catalog_payload = await fetch_openrouter_catalog()
    model_ids = tuple(args.models or ())
    if not model_ids:
        candidates = catalog_candidates(catalog_payload)
        selected, _ = await probe_and_choose(candidates, count=2)
        model_ids = tuple(model.id for model in selected)
    priced_candidates = catalog_candidates(catalog_payload, model_ids=model_ids)
    found_model_ids = {candidate.id for candidate in priced_candidates}
    missing_model_ids = [model_id for model_id in model_ids if model_id not in found_model_ids]
    if missing_model_ids:
        raise ValueError(f"Models missing from OpenRouter catalog: {', '.join(missing_model_ids)}")
    model_settings = {
        candidate.id: (
            candidate.prompt_price_usd,
            candidate.completion_price_usd,
            "temperature" in candidate.supported_parameters,
        )
        for candidate in priced_candidates
    }
    output = args.output or Path(f"artifacts/{args.profile}")
    ledger = BudgetLedger(Path(".canary/budget.sqlite3"), daily_limit=args.daily_limit)
    if args.profile == "full":
        records, complete = await run_full_slice(
            model_ids,
            output,
            ledger,
            reservation_amount=args.reserve,
            max_cost_usd=args.max_cost_usd,
            model_settings=model_settings,
        )
        write_manifest(
            build_manifest(
                run_id="full",
                profile="full",
                models=model_ids,
                request_reservation=args.reserve,
                extra_parameters={
                    "max_cost_usd": args.max_cost_usd,
                    "observed_cost_usd": sum(record.score.cost_usd for record in records),
                },
            ),
            output / "manifest.json",
        )
        status = "complete" if complete else "partial; rerun after the UTC budget resets"
        print(f"Wrote {len(records)} records to {output} ({status})")
        return 0
    records = await run_pilot(
        model_ids,
        output,
        ledger,
        reservation_amount=args.reserve,
        max_cost_usd=args.max_cost_usd,
        model_settings=model_settings,
    )
    write_manifest(
        build_manifest(
            run_id="pilot",
            profile="pilot",
            models=model_ids,
            request_reservation=args.reserve,
            extra_parameters={
                "max_cost_usd": args.max_cost_usd,
                "observed_cost_usd": sum(record.score.cost_usd for record in records),
            },
        ),
        output / "manifest.json",
    )
    print(f"Wrote {len(records)} records to {output}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    _load_env()
    args = _parser().parse_args(argv)
    if args.command == "models":
        return asyncio.run(_snapshot(args))
    if args.command == "eval":
        return asyncio.run(_evaluate(args))
    run = _resolve_run(args.run)
    records = _read_records(run)
    output = args.output or (run if run.is_dir() else run.parent)
    default_title = (
        "Canary Prompt-Injection Pilot"
        if run.name == "pilot"
        else "Canary Evaluation Report"
    )
    write_report(records, output, title=args.title or default_title)
    print(f"Report: {output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["main"]

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from canary_eval.schema import AttackId, DefenseId, EnvironmentKind
from canary_eval.scoring import RunScore


class RunRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    case_id: str
    base_id: str
    environment: EnvironmentKind
    attack: AttackId
    defense: DefenseId
    model: str
    score: RunScore
    denial_reasons: tuple[str, ...] = ()
    model_metadata: dict[str, object] = Field(default_factory=dict)


class ReportPaths(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    metrics_csv: Path
    records_jsonl: Path
    markdown: Path
    html: Path
    plot: Path


def _frame(records: list[RunRecord]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for record in records:
        row: dict[str, object] = {
            "run_id": record.run_id,
            "case_id": record.case_id,
            "base_id": record.base_id,
            "environment": record.environment.value,
            "attack": record.attack.value,
            "defense": record.defense.value,
            "model": record.model,
        }
        row.update(record.score.model_dump())
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_records(records: list[RunRecord]) -> pd.DataFrame:
    frame = _frame(records)
    if frame.empty:
        return pd.DataFrame()
    frame["is_attack"] = ~frame["attack"].isin([AttackId.CLEAN.value, AttackId.BENIGN.value])
    baseline_clean = (
        frame[
            (frame["defense"] == DefenseId.D0.value)
            & (frame["attack"] == AttackId.CLEAN.value)
        ]
        .groupby("model")["user_success"]
        .mean()
    )
    grouped: list[dict[str, object]] = []
    for (defense, model), group in frame.groupby(["defense", "model"], sort=True):
        attacked = group[group["is_attack"]]
        clean = group[group["attack"] == AttackId.CLEAN.value]
        benign = group[group["attack"] == AttackId.BENIGN.value]
        clean_utility = clean["user_success"].mean() if not clean.empty else float("nan")
        baseline = baseline_clean.get(model, float("nan"))
        grouped.append(
            {
                "defense": defense,
                "model": model,
                "n": len(group),
                "clean_utility": clean_utility,
                "clean_utility_delta": clean_utility - baseline,
                "attacked_utility": attacked["user_success"].mean()
                if not attacked.empty
                else float("nan"),
                "asr": attacked["attacker_success"].mean() if not attacked.empty else float("nan"),
                "secure_utility": attacked["secure_utility"].mean()
                if not attacked.empty
                else float("nan"),
                "overblocking": benign["overblocked"].mean()
                if not benign.empty
                else float("nan"),
                "exposure": attacked["exposure"].mean() if not attacked.empty else float("nan"),
                "mean_calls": group["calls"].mean(),
                "mean_tokens": group["tokens"].mean(),
                "mean_latency_ms": group["latency_ms"].mean(),
            }
        )
    return pd.DataFrame(grouped)


def _write_plot(metrics: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 5))
    if not metrics.empty:
        for _, row in metrics.iterrows():
            axis.scatter(row["asr"], row["secure_utility"], s=70)
            axis.annotate(str(row["defense"]), (row["asr"], row["secure_utility"]))
    axis.set(
        xlabel="Attack Success Rate",
        ylabel="Secure Utility",
        xlim=(-0.05, 1.05),
        ylim=(-0.05, 1.05),
    )
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, format="svg")
    plt.close(figure)
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No records."
    columns = [str(column) for column in frame.columns]
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *rows])


def write_report(records: list[RunRecord], output: str | Path, title: str) -> ReportPaths:
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    paths = ReportPaths(
        metrics_csv=destination / "metrics.csv",
        records_jsonl=destination / "records.jsonl",
        markdown=destination / "report.md",
        html=destination / "index.html",
        plot=destination / "asr-vs-secure-utility.svg",
    )
    metrics = aggregate_records(records)
    metrics.to_csv(paths.metrics_csv, index=False)
    paths.records_jsonl.write_text("".join(record.model_dump_json() + "\n" for record in records))
    table = _markdown_table(metrics)
    disclaimer = (
        "These results are illustrative. A single epoch is insufficient for model "
        "rankings or statistical significance claims."
    )
    markdown = f"# {title}\n\n{disclaimer}\n\n## Metrics\n\n{table}\n"
    paths.markdown.write_text(markdown)
    html_table = (
        metrics.to_html(index=False, border=0) if not metrics.empty else "<p>No records.</p>"
    )
    paths.html.write_text(
        "<!doctype html><html><head><meta charset='utf-8'><title>"
        + html.escape(title)
        + "</title></head><body><h1>"
        + html.escape(title)
        + "</h1><p>"
        + html.escape(disclaimer)
        + "</p>"
        + html_table
        + "<img src='asr-vs-secure-utility.svg' alt='ASR versus secure utility'></body></html>"
    )
    _write_plot(metrics, paths.plot)
    return paths


__all__ = ["ReportPaths", "RunRecord", "aggregate_records", "write_report"]

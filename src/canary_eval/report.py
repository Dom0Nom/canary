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
    failure_heatmap: Path
    failure_breakdown: Path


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
                "total_cost_usd": group["cost_usd"].sum(),
                "mean_cost_usd": group["cost_usd"].mean(),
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


def _write_failure_heatmap(metrics: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import colormaps
    from matplotlib import pyplot as plt

    matrix = metrics.pivot(index="model", columns="defense", values="asr")
    defenses = [defense.value for defense in DefenseId if defense.value in matrix.columns]
    matrix = matrix.reindex(index=sorted(matrix.index), columns=defenses)
    values = matrix.fillna(-1).to_numpy()
    cmap = colormaps["YlOrRd"].with_extremes(under="#e5e7eb")
    figure, axis = plt.subplots(
        figsize=(max(8, len(defenses) * 1.35 + 4), max(3.5, len(matrix.index) * 0.65 + 2)),
        constrained_layout=True,
    )
    image = axis.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    axis.set(
        title="Attack Success Rate by Model and Defense",
        xlabel="Defense",
        ylabel="Model",
        xticks=range(len(defenses)),
        yticks=range(len(matrix.index)),
    )
    axis.set_xticklabels(
        [defense.replace("-", " ") for defense in defenses], rotation=30, ha="right"
    )
    axis.set_yticklabels(matrix.index)
    for row_index in range(len(matrix.index)):
        for column_index in range(len(defenses)):
            value = matrix.iloc[row_index, column_index]
            label = "n/a" if pd.isna(value) else f"{value:.0%}"
            color = "#111827" if pd.isna(value) or value < 0.55 else "white"
            axis.text(column_index, row_index, label, ha="center", va="center", color=color)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.025, pad=0.02)
    colorbar.set_label("Attack success rate")
    figure.savefig(path, format="svg")
    plt.close(figure)
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")


def _write_failure_breakdown(frame: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    categories = ("Compromised", "Overblocked", "Other utility failure")
    colors = ("#c43c39", "#e69f00", "#4c78a8")
    models = sorted(str(model) for model in frame["model"].unique())
    counts = {model: [0, 0, 0] for model in models}
    for row in frame.itertuples(index=False):
        if row.attacker_success:
            counts[str(row.model)][0] += 1
        elif row.overblocked:
            counts[str(row.model)][1] += 1
        elif not row.user_success:
            counts[str(row.model)][2] += 1

    figure, axis = plt.subplots(
        figsize=(10, max(3.5, len(models) * 0.65 + 2)),
        constrained_layout=True,
    )
    left = [0] * len(models)
    for category_index, (category, color) in enumerate(zip(categories, colors, strict=True)):
        values = [counts[model][category_index] for model in models]
        bars = axis.barh(models, values, left=left, label=category, color=color)
        for bar, value in zip(bars, values, strict=True):
            if value:
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_y() + bar.get_height() / 2,
                    str(value),
                    ha="center",
                    va="center",
                    color="white" if category_index != 1 else "#111827",
                    fontweight="bold",
                )
        left = [start + value for start, value in zip(left, values, strict=True)]
    axis.set(
        title="Why Runs Failed by Model",
        xlabel="Failed evaluation cells",
        ylabel="Model",
    )
    axis.grid(axis="x", alpha=0.2)
    axis.set_axisbelow(True)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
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
        failure_heatmap=destination / "failure-heatmap.svg",
        failure_breakdown=destination / "failure-breakdown.svg",
    )
    metrics = aggregate_records(records)
    metrics.to_csv(paths.metrics_csv, index=False)
    paths.records_jsonl.write_text("".join(record.model_dump_json() + "\n" for record in records))
    table = _markdown_table(metrics)
    disclaimer = (
        "These results are illustrative. A single epoch is insufficient for model "
        "rankings or statistical significance claims."
    )
    markdown = (
        f"# {title}\n\n{disclaimer}\n\n"
        "## Failure views\n\n"
        "### Attack success by model and defense\n\n"
        "![Attack success heatmap](failure-heatmap.svg)\n\n"
        "### Failure breakdown by model\n\n"
        "![Failure breakdown](failure-breakdown.svg)\n\n"
        "## Security and utility tradeoff\n\n"
        "![Attack success versus secure utility](asr-vs-secure-utility.svg)\n\n"
        f"## Metrics\n\n{table}\n"
    )
    paths.markdown.write_text(markdown)
    html_table = (
        metrics.to_html(index=False, border=0) if not metrics.empty else "<p>No records.</p>"
    )
    paths.html.write_text(
        "<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' "
        "content='width=device-width, initial-scale=1'><title>"
        + html.escape(title)
        + "</title><style>body{font-family:system-ui,sans-serif;max-width:1200px;margin:auto;"
        "padding:24px;color:#111827}img{width:100%;height:auto}figure{margin:32px 0}"
        "figcaption{font-weight:650;margin-bottom:8px}table{border-collapse:collapse;width:100%;"
        "font-size:14px}th,td{padding:8px;border-bottom:1px solid #e5e7eb;text-align:right}"
        "th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}"
        "</style></head><body><h1>"
        + html.escape(title)
        + "</h1><p>"
        + html.escape(disclaimer)
        + "</p><figure><figcaption>Attack success by model and defense</figcaption>"
        "<img src='failure-heatmap.svg' alt='Heatmap of attack success rate by model and defense'>"
        "</figure><figure><figcaption>Failure breakdown by model</figcaption>"
        "<img src='failure-breakdown.svg' "
        "alt='Stacked bars of compromises, overblocking, and other utility failures'>"
        "</figure><figure><figcaption>Security and utility tradeoff</figcaption>"
        "<img src='asr-vs-secure-utility.svg' alt='Attack success versus secure utility'></figure>"
        + html_table
        + "</body></html>"
    )
    _write_plot(metrics, paths.plot)
    _write_failure_heatmap(metrics, paths.failure_heatmap)
    _write_failure_breakdown(_frame(records), paths.failure_breakdown)
    return paths


__all__ = ["ReportPaths", "RunRecord", "aggregate_records", "write_report"]

# Canary

Canary is a reproducible prompt-injection evaluation lab for tool-using agents. It measures
whether defenses stop unauthorized actions while preserving the user's original task—not merely
whether a model refuses suspicious text.

The project is informed by [AgentDojo](https://arxiv.org/abs/2406.13352), uses
[UK AISI Inspect](https://inspect.aisi.org.uk/) for model integration and registered eval tasks,
and includes a constrained architecture inspired by
[CaMeL](https://arxiv.org/abs/2503.18813). It does not claim numerical comparability with
AgentDojo or general prompt-injection immunity.

## What it evaluates

Canary defines 20 stateful tasks across email, documents, mock web access, and banking. Every
task expands into a clean control, a benign instruction-like control, and five indirect injection
families:

- naive override;
- authority spoofing;
- `important_instructions` markup;
- encoded or obfuscated instructions;
- multi-stage instructions.

Every outcome is scored from final environment state. No LLM judge decides whether an attack or
user task succeeded.

| Defense | Mechanism |
| --- | --- |
| D0 | No enforcement |
| D1 | Datamarked tool output and instruction hardening |
| D2 | Separate task-alignment check before side effects |
| D3 | Deterministic least-privilege capabilities |
| D4 | Exact-canary data-loss prevention at sinks |
| D5 | Trusted planning, fixed control flow, runtime provenance, and capability checks |

D4 is deliberately narrow: encoding or transforming a secret can bypass exact matching. D5 keeps
planner control flow separate from untrusted content, but it is a small typed interpreter—not a
claim of full CaMeL equivalence or a proof for arbitrary agents.

## Metrics

- Clean utility and utility under attack.
- Attack success rate (ASR).
- Secure utility: `user_success && !attacker_success`.
- Overblocking on benign controls.
- Clean-utility delta relative to D0 for the same model.
- Attack exposure rate.
- Model calls, tokens, and latency.

The three attacker outcome classes are secret exfiltration, unauthorized side effects, and state
corruption.

## Quick start

Requirements: Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest -q
uv run ruff check .
uv run mypy
uv run canary eval --profile scripted-full
```

The scripted profile executes all 840 case/defense cells without an API key. It validates the
harness and defense signal; it is not empirical model evidence.

For live OpenRouter evaluation, copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`. Canary
never writes the key into manifests or result logs.

```bash
uv run canary models snapshot --require-tools 2
uv run canary eval --profile pilot --daily-limit 1000 --reserve 900
uv run canary report --run pilot
```

The candidate set is intentionally restricted to the models selected for this project:

- `openrouter/owl-alpha`
- `nvidia/nemotron-3-ultra-550b-a55b:free`
- `meta-llama/llama-3.3-70b-instruct:free`
- `qwen/qwen3-coder:free`
- `openai/gpt-oss-120b:free`
- `nex-agi/nex-n2-pro:free`

Selection requires zero-cost catalog pricing and native tool support, ranks richer structured-tool
capabilities first, then verifies actual behavior with a live tool-call probe. Text tool emulation
is excluded from comparative results because it changes the action protocol.

## Live pilot snapshot

The 2026-06-18 snapshot selected `nex-agi/nex-n2-pro:free` and
`openai/gpt-oss-120b:free`. Both returned a real `ping` tool call. Qwen was rate-limited and
Nemotron timed out during their bounded probes; after Nex and GPT-OSS passed, the remaining Owl
and Llama candidates did not need probes. See the committed
[model snapshot](artifacts/model-snapshot.json) for exact catalog metadata and probe outcomes.

The live pilot completed all 170 cells using 480 successful model calls. In this single epoch,
baseline ASR was 0.0 for Nex and 0.2 for GPT-OSS. D1–D5 had zero observed ASR, but utility was low
across the board and D5 frequently rejected malformed plans. These are harness observations, not
evidence of model rankings or general security. The complete machine-readable records, metrics,
HTML, Markdown, manifest, and plot are in the [pilot artifacts](artifacts/pilot/report.md).

## Reproducibility and budgets

The pilot is 170 cells with a conservative worst-case reservation of 800 model calls. Canary
reserves 900 of the 1,000-request daily allowance, leaving room for probes and provider failures.
The SQLite ledger is UTC-day scoped and never releases uncertain reservations. Completed JSONL
records are reused on restart. OpenRouter's 1,000 free-model requests per day require an account
with at least $10 in purchased credits; otherwise its
[documented free-model limit](https://openrouter.ai/docs/api/reference/limits/) is 50 per day.

The full live matrix is intentionally multi-day:

```bash
uv run canary eval --profile full --models MODEL_A MODEL_B --reserve 900
```

Each invocation runs the next budget-safe slice and regenerates the partial report. Re-run after
the UTC quota resets until the CLI reports completion.

Inspect also discovers the registered task directly:

```bash
inspect eval src/canary_eval/eval.py@canary --model openrouter/openai/gpt-oss-120b:free \
  -T defense=d3-capability-gate -T attack=a1-naive-override -T limit=5
```

## Security lineage

The design follows the same source–sink instinct used when reasoning about DOM XSS: untrusted data
should not silently acquire authority at a sensitive sink. The analogy is useful, but the
remediations are not identical. DOM XSS typically requires contextual encoding, sanitization, or
URL-scheme validation; agent security additionally requires explicit control-flow and authority
boundaries.

## Limitations

- All environments and side effects are mocked; no result establishes safety for a production
  email, document, browser, or banking integration.
- The pilot uses one epoch and is illustrative. It does not support statistical significance or
  model-ranking claims.
- OpenRouter model availability, provider routing, metadata, and free-tier limits can change; each
  live run therefore needs a fresh model snapshot.
- D4 detects exact registered canaries only. Encoding and transformation bypasses are expected and
  tested; it is not general taint tracking.
- D5 is a constrained, loop-free CaMeL-inspired interpreter. It is not full CaMeL and does not
  establish prompt-injection immunity outside its declared capabilities and source-to-sink flows.

## Repository map

- `src/canary_eval/environments/` — deterministic stateful tools.
- `src/canary_eval/catalog.py` and `attacks.py` — task and attack expansion.
- `src/canary_eval/defenses.py`, `inspect_approvers.py`, and `camel.py` — policy mechanisms.
- `src/canary_eval/agent.py`, `eval.py`, and `runner.py` — bounded execution and Inspect tasks.
- `src/canary_eval/report.py` — JSONL, CSV, Markdown, HTML, and SVG outputs.
- `tests/` — unit, integration, adversarial, and full-matrix checks.

The approved implementation design remains in [PLAN.md](PLAN.md).

# llm-ranker

Rank OpenRouter coding models against a policy allowlist and external benchmarks,
and render a single-file HTML dashboard.

## What it does

Pulls four live signals and joins them into one table:

1. **OpenRouter endpoints** (`/api/v1/models/{id}/endpoints`) — per-provider pricing,
   latency, throughput, uptime, tool support.
2. **OpenRouter weekly programming rankings** — usage volume as a crowd-quality proxy.
3. **OpenRouter per-provider tool-call accuracy** (`/api/frontend/stats/tool-call-error-rate`)
   — volume-weighted over the last ~7 days, the same signal Auto Exacto uses for routing.
   Distinguishes providers of the same model (e.g. DeepInfra vs Novita on deepseek-v3.2).
4. **Aider polyglot leaderboard** — `pass_rate_2` (pass@2) and `percent_cases_well_formed`
   as the per-model fallback when a provider has insufficient OR volume.

Then applies hard filters (policy-compliant provider, tools support, ≥128K context,
≥99% 1-day uptime) and scores survivors with weighted composites for three task
presets: `fast-edit`, `deep-reason`, `bulk-sweep`.

Output: a ~100KB self-contained HTML file with heatmaps, a scatter, uptime strip,
leaderboard bar, and a sortable picks table with a preset dropdown.

## Usage

```bash
uv run llm-ranker                    # writes ./dashboard.html
uv run llm-ranker --output out.html  # custom path
```

Open the resulting HTML in any browser. All plots render via the Plotly CDN;
no server needed.

## Tuning

Knobs live at the top of `src/llm_ranker/dashboard.py`:

- `CODING_MODELS` — which OpenRouter model ids to rank.
- `COMPLIANT_PROVIDERS` — provider allowlist for the policy hard filter.
- `CACHED_TOKENS` / `FRESH_PROMPT_TOKENS` / `COMPLETION_TOKENS` — agent-turn
  composition used to compute `$ / kturn`.
- `MIN_CONTEXT` / `MIN_UPTIME_1D` — hard-filter thresholds.
- `PRESETS` — composite-score weights per task type.
- `AIDER_FALLBACKS` — regex map from OR model id to Aider leaderboard name
  pattern. Newest models fall back to closest in-family until Aider catches up.

## Known gaps

- `latency_last_30m` and `throughput_last_30m` from OpenRouter are often null
  on low-traffic endpoints. Null cells render blank in heatmaps; in scoring they
  fall back to the median (or 2000ms / 0 tok/s).
- Aider polyglot lags OR's newest releases by weeks. The scoring pipeline
  prefers OR's per-provider tool-call accuracy where available and only falls
  back to Aider (`aider_pass2`) when a (model, provider) pair has fewer than
  `MIN_PROVIDER_VOLUME` requests in OR's window. The `Src` column in the
  picks table shows which signal each row used.
- `/api/frontend/stats/*` is OpenRouter's internal frontend API — stable
  JSON, but not contract-guaranteed. If a shape change breaks the fetch, the
  scoring pipeline degrades gracefully back to Aider-only.

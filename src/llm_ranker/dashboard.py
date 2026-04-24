"""Build a single-file HTML dashboard of OpenRouter coding-model data."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import yaml
from plotly.subplots import make_subplots

from llm_ranker.openrouter_quality import collect_tool_call_quality

OR = "https://openrouter.ai"

# Hand-picked coding models. Keep small so heatmaps stay readable.
CODING_MODELS = [
    "anthropic/claude-sonnet-4.6",
    "anthropic/claude-opus-4.7",
    "anthropic/claude-opus-4.6",
    "deepseek/deepseek-v3.2",
    "deepseek/deepseek-v4-pro",
    "deepseek/deepseek-v4-flash",
    "moonshotai/kimi-k2.6",
    "moonshotai/kimi-k2.5",
    "minimax/minimax-m2.5",
    "minimax/minimax-m2.7",
    "qwen/qwen3-coder-plus",
    "qwen/qwen3-coder-flash",
    "z-ai/glm-5.1",
    "z-ai/glm-4.7",
    "openai/gpt-5.4",
    "openai/gpt-5.2-codex",
    "x-ai/grok-4.1-fast",
    "google/gemini-3-flash-preview",
]

# Providers considered policy-compliant per secure-sidecar plan (Western/US clouds).
COMPLIANT_PROVIDERS = {
    "azure", "bedrock", "google", "google-vertex", "together", "fireworks",
    "groq", "nvidia", "cerebras", "cloudflare", "deepinfra", "novita",
    "anthropic", "openai",
}

NATIVE_DIRECT = {"anthropic", "openai"}

# Typical agent-turn composition (tokens). Tune to your workload.
CACHED_TOKENS = 2000
FRESH_PROMPT_TOKENS = 500
COMPLETION_TOKENS = 500

MIN_CONTEXT = 128_000
MIN_UPTIME_1D = 99.0

PRESETS: dict[str, dict[str, float]] = {
    "fast-edit":   {"quality": 0.30, "cost": 0.20, "latency": 0.40, "throughput": 0.05, "leaderboard": 0.05},
    "deep-reason": {"quality": 0.55, "cost": 0.15, "latency": 0.10, "throughput": 0.05, "leaderboard": 0.15},
    "bulk-sweep":  {"quality": 0.20, "cost": 0.50, "latency": 0.05, "throughput": 0.15, "leaderboard": 0.10},
}

AIDER_FALLBACKS: dict[str, str] = {
    "anthropic/claude-sonnet-4.6":       r"claude-sonnet-4.*thinking",
    "anthropic/claude-opus-4.7":         r"claude-opus-4.*thinking",
    "anthropic/claude-opus-4.6":         r"claude-opus-4.*thinking",
    "deepseek/deepseek-v3.2":            r"deepseek[- ]v3\.2.*reason",
    "deepseek/deepseek-v4-pro":          r"deepseek[- ]v3\.2.*reason",
    "deepseek/deepseek-v4-flash":        r"deepseek[- ]v3\.2.*chat",
    "moonshotai/kimi-k2.6":              r"kimi[- ]?k2",
    "moonshotai/kimi-k2.5":              r"kimi[- ]?k2",
    "minimax/minimax-m2.5":              r"minimax[- ]m",
    "minimax/minimax-m2.7":              r"minimax[- ]m",
    "qwen/qwen3-coder-plus":             r"qwen3.*235b",
    "qwen/qwen3-coder-flash":            r"qwen3.*32b",
    "z-ai/glm-5.1":                      r"glm[- ]?4",
    "z-ai/glm-4.7":                      r"glm[- ]?4",
    "openai/gpt-5.4":                    r"^gpt-5 \(high\)",
    "openai/gpt-5.2-codex":              r"^gpt-5 \(high\)",
    "x-ai/grok-4.1-fast":                r"^grok-4 \(high\)",
    "google/gemini-3-flash-preview":     r"gemini-2\.5-pro.*think",
}


# ---------- fetchers ----------

def fetch_endpoints(client: httpx.Client, model_id: str) -> list[dict]:
    r = client.get(f"{OR}/api/v1/models/{model_id}/endpoints")
    if r.status_code != 200:
        return []
    eps = r.json().get("data", {}).get("endpoints", [])
    for e in eps:
        e["model_id"] = model_id
    return eps


def base_provider(tag: str) -> str:
    return (tag or "").split("/")[0].lower()


def fetch_rankings() -> pd.DataFrame:
    """Extract programming ranking data from the Next.js streaming payload."""
    r = httpx.get(f"{OR}/rankings/programming?view=week", timeout=30)
    r.raise_for_status()
    m = re.search(r'\\"rankingData\\":(\[.*?\])(?:,\\"|})', r.text)
    if not m:
        return pd.DataFrame()
    raw = m.group(1).replace('\\"', '"').replace("\\\\", "\\")
    try:
        rows = json.loads(raw)
    except json.JSONDecodeError:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    for c in ("total_prompt_tokens", "total_completion_tokens"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["total_tokens"] = df.get("total_prompt_tokens", 0) + df.get("total_completion_tokens", 0)
    return df


def fetch_aider() -> pd.DataFrame:
    """Pull Aider polyglot leaderboard and pick best variant per model pattern."""
    url = "https://raw.githubusercontent.com/Aider-AI/aider/main/aider/website/_data/polyglot_leaderboard.yml"
    try:
        r = httpx.get(url, timeout=30)
        r.raise_for_status()
        rows = yaml.safe_load(r.text) or []
    except Exception as e:
        print(f"  aider fetch failed: {e}")
        return pd.DataFrame()
    out = []
    for or_id, pattern in AIDER_FALLBACKS.items():
        rx = re.compile(pattern, re.IGNORECASE)
        matches = [r for r in rows if r.get("model") and rx.search(r["model"])]
        if not matches:
            continue
        best = max(matches, key=lambda r: r.get("pass_rate_2") or 0)
        out.append({
            "model": or_id,
            "aider_pass2": best.get("pass_rate_2"),
            "aider_well_formed": best.get("percent_cases_well_formed"),
            "aider_source": best.get("model"),
        })
    return pd.DataFrame(out)


def weekly_tokens_per_model(ranking: pd.DataFrame) -> pd.DataFrame:
    if ranking.empty:
        return pd.DataFrame(columns=["model", "weekly_tokens"])
    cutoff = ranking["date"].max() - pd.Timedelta(days=7)
    recent = ranking[ranking["date"] >= cutoff]
    recent = recent.assign(model=recent["model_permaslug"].str.replace(r"-2\d{7}$", "", regex=True))
    return recent.groupby("model", as_index=False)["total_tokens"].sum().rename(
        columns={"total_tokens": "weekly_tokens"})


def collect_endpoints(models: list[str] | None = None) -> pd.DataFrame:
    models = models or CODING_MODELS
    rows: list[dict] = []
    with httpx.Client(timeout=30) as client:
        for mid in models:
            for e in fetch_endpoints(client, mid):
                price = e.get("pricing") or {}
                rows.append({
                    "model": mid,
                    "provider": e.get("provider_name"),
                    "tag": e.get("tag"),
                    "base": base_provider(e.get("tag") or ""),
                    "context": e.get("context_length"),
                    "prompt_per_m": float(price.get("prompt", 0) or 0) * 1e6,
                    "completion_per_m": float(price.get("completion", 0) or 0) * 1e6,
                    "cache_read_per_m": float(price.get("input_cache_read", 0) or 0) * 1e6,
                    "latency_ms": e.get("latency_last_30m"),
                    "throughput_tps": e.get("throughput_last_30m"),
                    "uptime_1d": e.get("uptime_last_1d"),
                    "uptime_30m": e.get("uptime_last_30m"),
                    "status": e.get("status"),
                    "quantization": e.get("quantization"),
                    "supports_tools": "tools" in (e.get("supported_parameters") or []),
                    "supports_caching": bool(e.get("supports_implicit_caching")),
                })
    df = pd.DataFrame(rows)
    df["policy_ok"] = df["base"].isin(COMPLIANT_PROVIDERS)
    df["tier"] = df["base"].map(
        lambda b: "native-direct" if b in NATIVE_DIRECT
        else ("sidecar-allowed" if b in COMPLIANT_PROVIDERS else "blocked")
    )
    return df


# ---------- scoring ----------

def add_scores(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    cache = d["cache_read_per_m"].where(d["cache_read_per_m"] > 0, d["prompt_per_m"])
    d["turn_cost_usd"] = (
        cache * CACHED_TOKENS
        + d["prompt_per_m"] * FRESH_PROMPT_TOKENS
        + d["completion_per_m"] * COMPLETION_TOKENS
    ) / 1e6

    mask = (
        d["policy_ok"]
        & d["supports_tools"]
        & (d["context"].fillna(0) >= MIN_CONTEXT)
        & (d["uptime_1d"].fillna(0) >= MIN_UPTIME_1D)
        & (d["status"] == 0)
    )
    d["passes_filter"] = mask

    survivors = d[mask].copy()
    if survivors.empty:
        for p in PRESETS:
            d[f"score_{p}"] = np.nan
        return d

    def norm01(s: pd.Series, invert: bool = False) -> pd.Series:
        s = s.astype(float)
        lo, hi = s.min(), s.max()
        if not np.isfinite(lo) or not np.isfinite(hi) or hi == lo:
            return pd.Series(0.5, index=s.index)
        n = (s - lo) / (hi - lo)
        return (1 - n) if invert else n

    lat = survivors["latency_ms"].copy()
    lat = lat.fillna(lat.median() if lat.notna().any() else 2000)
    tput = survivors["throughput_tps"].fillna(0)
    # Quality: prefer OR's per-provider tool-call accuracy (varies between
    # providers of the same model, matching Auto Exacto's routing signal);
    # fall back to Aider's per-model pass@2 where OR has no stable data yet.
    or_quality = survivors.get("tool_call_accuracy")
    aider_quality = survivors["aider_pass2"]
    if or_quality is None:
        quality = aider_quality.fillna(0)
    else:
        quality = or_quality.where(or_quality.notna(), aider_quality).fillna(0)
    leader = survivors["weekly_tokens"].fillna(0)

    sig = pd.DataFrame({
        "quality":     norm01(quality),
        "cost":        norm01(survivors["turn_cost_usd"], invert=True),
        "latency":     norm01(lat, invert=True),
        "throughput":  norm01(tput),
        "leaderboard": norm01(np.log1p(leader)),
    }, index=survivors.index)

    for preset, weights in PRESETS.items():
        survivors[f"score_{preset}"] = sum(sig[k] * w for k, w in weights.items())

    for preset in PRESETS:
        d[f"score_{preset}"] = survivors[f"score_{preset}"]

    # Record which signal supplied the quality term for each row. Lets the
    # table show "or" vs "aider" so we can eyeball agreement for a week
    # before swapping Aider out entirely.
    has_or = d.get("tool_call_accuracy", pd.Series(index=d.index, dtype=float)).notna()
    has_aider = d["aider_pass2"].notna() if "aider_pass2" in d.columns else pd.Series(False, index=d.index)
    d["quality_source"] = np.where(has_or, "or", np.where(has_aider, "aider", "none"))
    return d


# ---------- figures ----------

TEMPLATE = "plotly_dark"


def heatmap(df: pd.DataFrame, value: str, title: str, hover_fmt: str, log: bool = False) -> go.Figure:
    pivot = df.pivot_table(index="model", columns="provider", values=value, aggfunc="mean")
    raw = pivot.to_numpy(dtype=float)
    if log:
        z = np.where(raw > 0, np.log10(raw), np.nan)
        fig = go.Figure(go.Heatmap(
            z=z, x=pivot.columns, y=pivot.index,
            colorscale="Viridis", colorbar=dict(title=f"log10 {value}"),
            customdata=raw,
            hovertemplate=f"%{{y}} @ %{{x}}<br>{value}=%{{customdata:{hover_fmt}}}<extra></extra>",
        ))
    else:
        fig = go.Figure(go.Heatmap(
            z=raw, x=pivot.columns, y=pivot.index,
            colorscale="Viridis", colorbar=dict(title=value),
            hovertemplate=f"%{{y}} @ %{{x}}<br>{value}=%{{z:{hover_fmt}}}<extra></extra>",
        ))
    fig.update_layout(title=title, template=TEMPLATE, height=max(420, 28 * len(pivot.index)),
                      margin=dict(l=220, r=40, t=60, b=120), xaxis_tickangle=-45)
    return fig


def scatter_price_vs_throughput(df: pd.DataFrame) -> go.Figure:
    d = df.dropna(subset=["throughput_tps", "completion_per_m"]).copy()
    if d.empty:
        return go.Figure().update_layout(title="Price vs Throughput — no data", template=TEMPLATE)
    fig = px.scatter(
        d, x="completion_per_m", y="throughput_tps",
        color="tier", symbol="policy_ok",
        size=d["context"].fillna(65536).clip(lower=65536) / 32000,
        hover_data={"model": True, "provider": True, "tag": True,
                    "prompt_per_m": ":.2f", "completion_per_m": ":.2f",
                    "latency_ms": ":.0f", "uptime_1d": ":.1f"},
        template=TEMPLATE,
        title="Price ($/M completion) vs Throughput (tok/s) — size = context length, shape = policy-compliant",
    )
    fig.update_xaxes(type="log", title="$/M completion tokens (log)")
    fig.update_yaxes(title="throughput (tok/s, 30m)")
    fig.update_layout(height=560, margin=dict(l=60, r=40, t=60, b=60))
    return fig


def uptime_strip(df: pd.DataFrame) -> go.Figure:
    d = df.copy()
    d["row"] = d["model"] + "  |  " + d["provider"].fillna("?")
    d = d.sort_values(["model", "provider"]).reset_index(drop=True)
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True,
                        subplot_titles=("Uptime last 30m (%)", "Uptime last 1d (%)"))
    for col, field in ((1, "uptime_30m"), (2, "uptime_1d")):
        fig.add_trace(go.Bar(
            x=d[field], y=d["row"], orientation="h",
            marker=dict(color=d[field], colorscale=[[0, "#b91c1c"], [0.99, "#f59e0b"], [1, "#16a34a"]],
                        cmin=95, cmax=100),
            hovertemplate="%{y}<br>" + field + "=%{x:.2f}%<extra></extra>",
            showlegend=False,
        ), row=1, col=col)
        fig.update_xaxes(range=[90, 100], row=1, col=col)
    fig.update_layout(title="Endpoint uptime", template=TEMPLATE,
                      height=max(520, 16 * len(d)), margin=dict(l=260, r=20, t=70, b=40))
    return fig


def leaderboard(ranking: pd.DataFrame) -> go.Figure:
    if ranking.empty:
        return go.Figure().update_layout(title="Weekly programming leaderboard — data unavailable",
                                         template=TEMPLATE)
    cutoff = ranking["date"].max() - pd.Timedelta(days=7)
    recent = ranking[ranking["date"] >= cutoff]
    agg = (recent.groupby("model_permaslug")["total_tokens"].sum()
           .sort_values(ascending=False).head(20).reset_index())
    agg["model"] = agg["model_permaslug"].str.replace(r"-2\d{7}$", "", regex=True)
    agg["tier"] = agg["model_permaslug"].map(
        lambda m: "native-direct" if m.split("/")[0] in NATIVE_DIRECT
        else ("sidecar-allowed" if m.split("/")[0] in {"deepseek", "moonshotai", "qwen", "minimax", "z-ai", "mistralai"} else "review")
    )
    fig = px.bar(agg, x="total_tokens", y="model", color="tier", orientation="h",
                 template=TEMPLATE,
                 title="Programming leaderboard — last 7 days (tokens, top 20)")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=620, margin=dict(l=260, r=40, t=60, b=60))
    return fig


# ---------- scored table ----------

def scored_table_html(df: pd.DataFrame) -> str:
    survivors = df[df["passes_filter"]].copy()
    if survivors.empty:
        return '<div class="section"><h2>Daily picks</h2><p class="muted">No endpoints survived hard filters.</p></div>'

    def fmt_tool_call(r: pd.Series) -> str:
        acc = r.get("tool_call_accuracy")
        vol = r.get("tool_call_volume")
        if pd.isna(acc):
            if pd.notna(vol) and vol > 0:
                return f'<span title="low volume ({int(vol)} req) — not used" class="muted">{100 - r["tool_call_error_pct"]:.1f}*</span>'
            return "—"
        return f'<span title="{int(vol)} req">{acc:.1f}</span>'

    fmt = {
        "aider_pass2": lambda v: "—" if pd.isna(v) else f"{v:.1f}",
        "aider_well_formed": lambda v: "—" if pd.isna(v) else f"{v:.1f}",
        "turn_cost_usd": lambda v: f"${v*1000:.3f}/kturn" if pd.notna(v) else "—",
        "latency_ms": lambda v: "—" if pd.isna(v) else f"{v:.0f}",
        "throughput_tps": lambda v: "—" if pd.isna(v) else f"{v:.0f}",
        "uptime_1d": lambda v: "—" if pd.isna(v) else f"{v:.2f}%",
        "weekly_tokens": lambda v: "—" if pd.isna(v) or v == 0 else f"{v/1e9:.1f}B",
    }

    rows_html = []
    for _, r in survivors.iterrows():
        attrs = " ".join(
            f'data-score-{p}="{0 if pd.isna(r[f"score_{p}"]) else r[f"score_{p}"]:.4f}"'
            for p in PRESETS
        )
        src = r.get("quality_source") or "none"
        src_badge = (
            '<span style="font-family:ui-monospace,monospace;font-size:10px;padding:1px 6px;border-radius:3px;background:#14532d;color:#bbf7d0;">OR</span>'
            if src == "or"
            else '<span style="font-family:ui-monospace,monospace;font-size:10px;padding:1px 6px;border-radius:3px;background:#1e3a8a;color:#bfdbfe;">AIDER</span>'
            if src == "aider"
            else '<span class="muted" style="font-family:ui-monospace,monospace;font-size:10px;">—</span>'
        )
        rows_html.append(f"""<tr {attrs} data-model="{r['model']}" data-provider="{r['provider']}">
  <td class="model">{r['model']}</td>
  <td>{r['provider']}</td>
  <td>{src_badge}</td>
  <td>{fmt_tool_call(r)}</td>
  <td>{fmt['aider_pass2'](r['aider_pass2'])}</td>
  <td>{fmt['aider_well_formed'](r['aider_well_formed'])}</td>
  <td>{fmt['turn_cost_usd'](r['turn_cost_usd'])}</td>
  <td>{fmt['latency_ms'](r['latency_ms'])}</td>
  <td>{fmt['throughput_tps'](r['throughput_tps'])}</td>
  <td>{fmt['uptime_1d'](r['uptime_1d'])}</td>
  <td>{fmt['weekly_tokens'](r['weekly_tokens'])}</td>
  <td class="score"></td>
</tr>""")

    preset_opts = "".join(f'<option value="{p}">{p}</option>' for p in PRESETS)
    weights_json = json.dumps(PRESETS)

    return f"""<div class="section"><h2>Daily picks — composite score by task preset</h2>
<p class="muted">
  Hard filters applied: policy-compliant provider, tools support, context ≥ {MIN_CONTEXT//1000}K,
  uptime ≥ {MIN_UPTIME_1D}%. Turn cost assumes {CACHED_TOKENS} cached + {FRESH_PROMPT_TOKENS} fresh prompt +
  {COMPLETION_TOKENS} completion tokens per turn. Quality signal: OpenRouter's per-provider tool-call
  accuracy (volume-weighted, last ~7d) where available, else Aider polyglot pass@2 — the "Src" column
  shows which. A <code>*</code> on OR means data exists but volume is below the noise floor; that row
  falls through to Aider for scoring.
</p>
<label class="muted" style="display:inline-block;margin:8px 0;">
  Task preset:
  <select id="preset-select" style="background:#1f2937;color:#e5e7eb;border:1px solid #374151;border-radius:6px;padding:6px 10px;margin-left:8px;">
    {preset_opts}
  </select>
  <span id="weights-display" style="margin-left:16px;font-family:ui-monospace,monospace;font-size:12px;"></span>
</label>
<div style="overflow-x:auto;">
<table id="scored-table" style="width:100%;border-collapse:collapse;font-size:13px;">
  <thead><tr style="text-align:left;border-bottom:1px solid #374151;">
    <th style="padding:8px 10px;">Model</th>
    <th style="padding:8px 10px;">Provider</th>
    <th style="padding:8px 10px;" title="Which signal supplied the quality term">Src</th>
    <th style="padding:8px 10px;" title="OpenRouter per-provider tool-call accuracy (100 - err%), volume-weighted">OR tool-call %</th>
    <th style="padding:8px 10px;" title="Aider polyglot pass@2 (%)">Aider pass@2</th>
    <th style="padding:8px 10px;" title="Aider well-formed response rate (%)">Well-formed</th>
    <th style="padding:8px 10px;" title="Cost per 1000 agent turns">$ / kturn</th>
    <th style="padding:8px 10px;">Latency</th>
    <th style="padding:8px 10px;">Throughput</th>
    <th style="padding:8px 10px;">Uptime 1d</th>
    <th style="padding:8px 10px;" title="Weekly tokens on programming category">Weekly vol</th>
    <th style="padding:8px 10px;">Score</th>
  </tr></thead>
  <tbody>
  {''.join(rows_html)}
  </tbody>
</table>
</div>
<style>
  #scored-table td {{ padding: 6px 10px; border-bottom: 1px solid #1f2937; }}
  #scored-table td.model {{ font-family: ui-monospace, monospace; color: #93c5fd; }}
  #scored-table td.score {{ font-family: ui-monospace, monospace; font-weight: 600; }}
  #scored-table tr.top1 {{ background: #14532d; }}
  #scored-table tr.top2 {{ background: #1c3a2a; }}
  #scored-table tr.top3 {{ background: #1a3024; }}
</style>
<script>
  const PRESET_WEIGHTS = {weights_json};
  const sel = document.getElementById('preset-select');
  const weightsDisplay = document.getElementById('weights-display');
  function resort() {{
    const p = sel.value;
    const tbody = document.querySelector('#scored-table tbody');
    const rows = Array.from(tbody.querySelectorAll('tr'));
    rows.forEach(r => {{
      r.classList.remove('top1','top2','top3');
      const s = parseFloat(r.getAttribute('data-score-' + p)) || 0;
      r.querySelector('.score').textContent = s.toFixed(3);
    }});
    rows.sort((a,b) => {{
      const sa = parseFloat(a.getAttribute('data-score-' + p)) || 0;
      const sb = parseFloat(b.getAttribute('data-score-' + p)) || 0;
      return sb - sa;
    }});
    rows.forEach((r,i) => {{
      if (i===0) r.classList.add('top1');
      else if (i===1) r.classList.add('top2');
      else if (i===2) r.classList.add('top3');
      tbody.appendChild(r);
    }});
    const w = PRESET_WEIGHTS[p];
    weightsDisplay.textContent = Object.entries(w).map(([k,v]) => k+'='+v).join(' · ');
  }}
  sel.addEventListener('change', resort);
  resort();
</script>
</div>
"""


# ---------- assemble ----------

def build(output: Path) -> Path:
    print("Fetching endpoints for", len(CODING_MODELS), "models...")
    df = collect_endpoints()
    print(f"  got {len(df)} endpoint rows across {df['model'].nunique()} models")

    print("Fetching weekly programming rankings...")
    ranking = fetch_rankings()
    print(f"  got {len(ranking)} ranking rows")

    print("Fetching Aider polyglot leaderboard...")
    aider = fetch_aider()
    print(f"  matched {len(aider)} models")

    print("Fetching OpenRouter per-provider tool-call accuracy...")
    try:
        or_quality = collect_tool_call_quality(CODING_MODELS)
        print(f"  got {len(or_quality)} (model, provider) rows")
    except Exception as e:
        print(f"  OR tool-call fetch failed: {e}")
        or_quality = pd.DataFrame(columns=[
            "model", "or_provider", "tool_call_accuracy",
            "tool_call_error_pct", "tool_call_volume", "tool_call_days",
        ])

    weekly = weekly_tokens_per_model(ranking)
    df = (df
          .merge(aider, on="model", how="left")
          .merge(or_quality, left_on=["model", "provider"], right_on=["model", "or_provider"], how="left")
          .drop(columns=["or_provider"], errors="ignore")
          .merge(weekly, on="model", how="left"))
    df = add_scores(df)
    n_passed = int(df["passes_filter"].sum())
    print(f"  {n_passed} / {len(df)} endpoints pass hard filters")

    figs = [
        ("Leaderboard — weekly programming category", leaderboard(ranking)),
        ("Price — $/M completion tokens", heatmap(df, "completion_per_m", "Completion price ($/M tokens)", ".3f", log=True)),
        ("Latency — ms (p50 last 30m)", heatmap(df, "latency_ms", "Latency (ms, last 30m)", ".0f")),
        ("Throughput — tokens/sec", heatmap(df, "throughput_tps", "Throughput (tok/s, last 30m)", ".1f")),
        ("Price vs Throughput scatter", scatter_price_vs_throughput(df)),
        ("Uptime strip", uptime_strip(df)),
    ]

    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    compliant = sorted(COMPLIANT_PROVIDERS)
    summary = df.groupby("tier").size().to_dict()

    body = [f"""<!doctype html>
<html><head><meta charset=\"utf-8\"/>
<title>OpenRouter coding-model dashboard</title>
<script src=\"https://cdn.plot.ly/plotly-2.35.2.min.js\"></script>
<style>
  :root {{ color-scheme: dark; }}
  body {{ font-family: ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif;
         background: #0b0e12; color: #e5e7eb; margin: 0; padding: 24px 32px; }}
  h1 {{ margin: 0 0 8px; font-weight: 600; }}
  .muted {{ color: #9ca3af; }}
  .stats {{ display: flex; gap: 16px; margin: 16px 0 24px; flex-wrap: wrap; }}
  .pill {{ background: #1f2937; padding: 6px 12px; border-radius: 999px; font-size: 13px; }}
  .section {{ margin-top: 32px; padding-top: 16px; border-top: 1px solid #1f2937; }}
  code {{ background: #111827; padding: 2px 6px; border-radius: 4px; }}
</style></head><body>
<h1>OpenRouter — coding models</h1>
<div class=\"muted\">Generated {generated} · {len(df)} endpoints across {df['model'].nunique()} models</div>
<div class=\"stats\">
  <span class=\"pill\">native-direct: {summary.get('native-direct', 0)}</span>
  <span class=\"pill\">sidecar-allowed: {summary.get('sidecar-allowed', 0)}</span>
  <span class=\"pill\">blocked: {summary.get('blocked', 0)}</span>
  <span class=\"pill\" style=\"background:#14532d;\">passes hard filter: {n_passed}</span>
  <span class=\"pill muted\">policy allowlist: {', '.join(compliant)}</span>
</div>
<p class=\"muted\">Data source: <code>/api/v1/models/{{id}}/endpoints</code> + <code>/rankings/programming</code>.
Null cells = no telemetry for that endpoint in the last window.</p>
"""]

    body.append(scored_table_html(df))

    for i, (title, fig) in enumerate(figs):
        body.append(f'<div class="section"><h2>{title}</h2>')
        include_js = "cdn" if i == 0 else False
        body.append(fig.to_html(full_html=False, include_plotlyjs=include_js))
        body.append("</div>")
    body.append("</body></html>")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(body), encoding="utf-8")
    print(f"Wrote {output} ({output.stat().st_size/1024:.0f} KB)")
    return output

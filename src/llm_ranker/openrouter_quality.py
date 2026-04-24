"""Per-provider tool-call accuracy from OpenRouter's frontend stats API.

OpenRouter surfaces a live, per-provider tool-call error rate on each model's
performance tab (e.g. /moonshotai/kimi-k2.5/performance). The data is backed by
two undocumented-but-stable frontend JSON endpoints:

    GET /api/frontend/models
        All models with `slug` (user-facing id) and `permaslug` (versioned id).

    GET /api/frontend/stats/endpoint?permaslug=<permaslug>&variant=standard
        Per-endpoint (=provider variant) metadata. We use this to map the
        opaque endpoint UUIDs returned by the tool-call stats back to a
        human-readable provider name.

    GET /api/frontend/stats/tool-call-error-rate?permaslug=<permaslug>
        Daily timeseries. Each day has `y[endpoint_id] = err_pct` and
        `volume[endpoint_id] = request_count`.

Aggregation: volume-weighted error rate across the returned window (typically
~7 days). Providers below `MIN_PROVIDER_VOLUME` requests total are treated as
too noisy and their accuracy is reported as NaN so downstream scoring falls
back to the per-model Aider signal.
"""
from __future__ import annotations

from typing import Iterable

import httpx
import pandas as pd

OR = "https://openrouter.ai"

# Minimum total request volume across the window before a provider's error
# rate is considered a stable signal. 1000 is conservative — at 1% error rate,
# the standard error is ~0.3pp, small enough to matter less than the composite
# noise floor.
MIN_PROVIDER_VOLUME = 1000

_MODELS_PATH = "/api/frontend/models"
_ENDPOINT_PATH = "/api/frontend/stats/endpoint"
_TOOL_CALL_PATH = "/api/frontend/stats/tool-call-error-rate"


def fetch_permaslug_map(client: httpx.Client) -> dict[str, str]:
    """Return slug → permaslug for every model OpenRouter knows about."""
    r = client.get(f"{OR}{_MODELS_PATH}")
    r.raise_for_status()
    payload = r.json()
    models = payload.get("data", payload) if isinstance(payload, dict) else payload
    out: dict[str, str] = {}
    for m in models or []:
        slug = m.get("slug")
        permaslug = m.get("permaslug")
        if slug and permaslug:
            out[slug] = permaslug
    return out


def fetch_endpoint_labels(client: httpx.Client, permaslug: str) -> dict[str, str]:
    """Return endpoint_id → provider_name for one model.

    The frontend payload names endpoints like "Chutes | moonshotai/kimi-k2.5-0127";
    we split on "|" and take the provider prefix, matching the `provider_name`
    field returned by the public `/api/v1/models/{id}/endpoints`.
    """
    r = client.get(f"{OR}{_ENDPOINT_PATH}", params={"permaslug": permaslug, "variant": "standard"})
    if r.status_code != 200:
        return {}
    data = r.json().get("data") or []
    out: dict[str, str] = {}
    for ep in data:
        ep_id = ep.get("id")
        name = ep.get("name") or ""
        provider = name.split("|", 1)[0].strip() if "|" in name else name.strip()
        if ep_id and provider:
            out[ep_id] = provider
    return out


def fetch_tool_call_error_rate(client: httpx.Client, permaslug: str) -> pd.DataFrame:
    """Aggregate the daily timeseries into one row per endpoint (=provider variant).

    Returns columns: endpoint_id, tool_error_pct (volume-weighted), tool_volume,
    tool_days (number of days the provider appears in the window).
    """
    r = client.get(f"{OR}{_TOOL_CALL_PATH}", params={"permaslug": permaslug})
    if r.status_code != 200:
        return pd.DataFrame(columns=["endpoint_id", "tool_error_pct", "tool_volume", "tool_days"])
    days = r.json().get("data") or []

    acc: dict[str, dict[str, float]] = {}
    for day in days:
        err_by_ep = day.get("y") or {}
        vol_by_ep = day.get("volume") or {}
        for ep_id, err_pct in err_by_ep.items():
            v = float(vol_by_ep.get(ep_id, 0) or 0)
            rec = acc.setdefault(ep_id, {"err_times_vol": 0.0, "volume": 0.0, "days": 0})
            rec["err_times_vol"] += float(err_pct) * v
            rec["volume"] += v
            rec["days"] += 1

    rows = []
    for ep_id, rec in acc.items():
        err = (rec["err_times_vol"] / rec["volume"]) if rec["volume"] > 0 else float("nan")
        rows.append({
            "endpoint_id": ep_id,
            "tool_error_pct": err,
            "tool_volume": rec["volume"],
            "tool_days": rec["days"],
        })
    return pd.DataFrame(rows, columns=["endpoint_id", "tool_error_pct", "tool_volume", "tool_days"])


def collect_tool_call_quality(
    model_slugs: Iterable[str],
    min_volume: float = MIN_PROVIDER_VOLUME,
    client: httpx.Client | None = None,
) -> pd.DataFrame:
    """Per-(model, provider) tool-call accuracy for the given OR model slugs.

    Columns: model, or_provider, tool_call_accuracy (100 - err%, NaN if volume
    below threshold), tool_call_error_pct, tool_call_volume, tool_call_days.
    Rows missing from the upstream data are simply absent — callers should
    left-merge and treat missing as NaN.
    """
    owns_client = client is None
    if owns_client:
        client = httpx.Client(timeout=30)
    try:
        perma_map = fetch_permaslug_map(client)
        rows: list[dict] = []
        for slug in model_slugs:
            permaslug = perma_map.get(slug)
            if not permaslug:
                continue
            labels = fetch_endpoint_labels(client, permaslug)
            df = fetch_tool_call_error_rate(client, permaslug)
            if df.empty:
                continue
            # OR may expose multiple endpoint variants (e.g. different context
            # lengths or quantizations) for the same provider_name. Collapse
            # them by volume-weighting their error rates so callers see one
            # row per (model, provider) and the merge into the public
            # endpoints df can't fan out.
            by_provider: dict[str, dict[str, float]] = {}
            for _, row in df.iterrows():
                provider = labels.get(row["endpoint_id"])
                if not provider:
                    continue
                v = float(row["tool_volume"])
                err = float(row["tool_error_pct"])
                agg = by_provider.setdefault(provider, {
                    "err_times_vol": 0.0, "volume": 0.0, "days": 0,
                })
                if v > 0 and not pd.isna(err):
                    agg["err_times_vol"] += err * v
                    agg["volume"] += v
                agg["days"] = max(agg["days"], int(row["tool_days"]))

            for provider, agg in by_provider.items():
                if agg["volume"] > 0:
                    err_pct = agg["err_times_vol"] / agg["volume"]
                else:
                    err_pct = float("nan")
                accuracy = (100.0 - err_pct) if agg["volume"] >= min_volume else float("nan")
                rows.append({
                    "model": slug,
                    "or_provider": provider,
                    "tool_call_accuracy": accuracy,
                    "tool_call_error_pct": err_pct,
                    "tool_call_volume": agg["volume"],
                    "tool_call_days": agg["days"],
                })
    finally:
        if owns_client:
            client.close()

    return pd.DataFrame(rows, columns=[
        "model", "or_provider", "tool_call_accuracy",
        "tool_call_error_pct", "tool_call_volume", "tool_call_days",
    ])

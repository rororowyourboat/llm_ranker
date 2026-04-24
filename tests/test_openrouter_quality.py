"""Tests for the per-provider tool-call accuracy fetcher.

All HTTP traffic is mocked via respx so these tests run offline.
"""
from __future__ import annotations

import math

import httpx
import pytest
import respx

from llm_ranker.openrouter_quality import (
    MIN_PROVIDER_VOLUME,
    collect_tool_call_quality,
    fetch_endpoint_labels,
    fetch_permaslug_map,
    fetch_tool_call_error_rate,
)

OR = "https://openrouter.ai"


# ---------- unit: fetch_permaslug_map ----------

@respx.mock
def test_permaslug_map_skips_rows_missing_fields() -> None:
    respx.get(f"{OR}/api/frontend/models").mock(return_value=httpx.Response(200, json={"data": [
        {"slug": "a/a", "permaslug": "a/a-20260101"},
        {"slug": "b/b"},                     # missing permaslug
        {"permaslug": "c/c-20260101"},       # missing slug
        {"slug": "d/d", "permaslug": None},  # null permaslug
    ]}))
    with httpx.Client() as c:
        m = fetch_permaslug_map(c)
    assert m == {"a/a": "a/a-20260101"}


@respx.mock
def test_permaslug_map_handles_top_level_list() -> None:
    """Some frontend endpoints return a bare list instead of {"data": [...]}."""
    respx.get(f"{OR}/api/frontend/models").mock(return_value=httpx.Response(200, json=[
        {"slug": "x/x", "permaslug": "x/x-20260101"},
    ]))
    with httpx.Client() as c:
        assert fetch_permaslug_map(c) == {"x/x": "x/x-20260101"}


# ---------- unit: fetch_endpoint_labels ----------

@respx.mock
def test_endpoint_labels_splits_provider_prefix() -> None:
    respx.get(f"{OR}/api/frontend/stats/endpoint").mock(return_value=httpx.Response(200, json={"data": [
        {"id": "ep-chutes", "name": "Chutes | foo/bar-20260101"},
        {"id": "ep-together", "name": "Together | foo/bar-20260101"},
        {"id": "ep-noname", "name": ""},              # dropped
        {"name": "No id | foo"},                       # dropped (no id)
        {"id": "ep-nopipe", "name": "BareProvider"},   # no pipe — whole name becomes provider
    ]}))
    with httpx.Client() as c:
        labels = fetch_endpoint_labels(c, "foo/bar-20260101")
    assert labels == {
        "ep-chutes": "Chutes",
        "ep-together": "Together",
        "ep-nopipe": "BareProvider",
    }


@respx.mock
def test_endpoint_labels_returns_empty_on_non_200() -> None:
    respx.get(f"{OR}/api/frontend/stats/endpoint").mock(return_value=httpx.Response(404))
    with httpx.Client() as c:
        assert fetch_endpoint_labels(c, "doesnt/exist") == {}


# ---------- unit: fetch_tool_call_error_rate (volume weighting) ----------

@respx.mock
def test_error_rate_is_volume_weighted_across_days() -> None:
    # Day 1: provider A has 5% err @ 100 vol, provider B has 10% @ 1000
    # Day 2: provider A has 1% err @ 900 vol,  provider B has 2%  @ 100
    # Expected A weighted err = (5*100 + 1*900) / 1000 = 1.4%
    # Expected B weighted err = (10*1000 + 2*100) / 1100 = 9.2727...%
    respx.get(f"{OR}/api/frontend/stats/tool-call-error-rate").mock(return_value=httpx.Response(200, json={
        "data": [
            {"x": "2026-04-20", "y": {"A": 5,  "B": 10}, "volume": {"A": 100, "B": 1000}},
            {"x": "2026-04-21", "y": {"A": 1,  "B": 2},  "volume": {"A": 900, "B": 100}},
        ]
    }))
    with httpx.Client() as c:
        df = fetch_tool_call_error_rate(c, "foo/bar")
    by_ep = df.set_index("endpoint_id").to_dict(orient="index")
    assert by_ep["A"]["tool_volume"] == 1000
    assert by_ep["A"]["tool_days"] == 2
    assert math.isclose(by_ep["A"]["tool_error_pct"], 1.4, rel_tol=1e-6)
    assert math.isclose(by_ep["B"]["tool_error_pct"], (10*1000 + 2*100)/1100, rel_tol=1e-6)


@respx.mock
def test_error_rate_zero_volume_yields_nan() -> None:
    """A provider that appears in y but has 0 volume shouldn't divide by zero."""
    respx.get(f"{OR}/api/frontend/stats/tool-call-error-rate").mock(return_value=httpx.Response(200, json={
        "data": [{"x": "2026-04-20", "y": {"Z": 42}, "volume": {"Z": 0}}]
    }))
    with httpx.Client() as c:
        df = fetch_tool_call_error_rate(c, "foo/bar")
    row = df.set_index("endpoint_id").loc["Z"]
    assert row["tool_volume"] == 0
    assert math.isnan(row["tool_error_pct"])


@respx.mock
def test_error_rate_empty_on_non_200() -> None:
    respx.get(f"{OR}/api/frontend/stats/tool-call-error-rate").mock(return_value=httpx.Response(500))
    with httpx.Client() as c:
        df = fetch_tool_call_error_rate(c, "foo/bar")
    assert df.empty
    assert list(df.columns) == ["endpoint_id", "tool_error_pct", "tool_volume", "tool_days"]


# ---------- integration: collect_tool_call_quality ----------

@respx.mock
def test_collect_joins_endpoints_and_filters_low_volume() -> None:
    respx.get(f"{OR}/api/frontend/models").mock(return_value=httpx.Response(200, json={"data": [
        {"slug": "acme/model-a", "permaslug": "acme/model-a-20260101"},
        {"slug": "acme/model-b", "permaslug": "acme/model-b-20260101"},
    ]}))

    # model-a: one high-volume provider, one below threshold
    respx.get(
        f"{OR}/api/frontend/stats/endpoint",
        params={"permaslug": "acme/model-a-20260101", "variant": "standard"},
    ).mock(return_value=httpx.Response(200, json={"data": [
        {"id": "ep-high", "name": "Fireworks | acme/model-a-20260101"},
        {"id": "ep-low", "name": "TinyProv | acme/model-a-20260101"},
    ]}))
    respx.get(
        f"{OR}/api/frontend/stats/tool-call-error-rate",
        params={"permaslug": "acme/model-a-20260101"},
    ).mock(return_value=httpx.Response(200, json={"data": [
        {"x": "2026-04-20",
         "y": {"ep-high": 4.0, "ep-low": 10.0},
         "volume": {"ep-high": 10000, "ep-low": 50}},
    ]}))

    # model-b: empty data (should produce no rows)
    respx.get(
        f"{OR}/api/frontend/stats/endpoint",
        params={"permaslug": "acme/model-b-20260101", "variant": "standard"},
    ).mock(return_value=httpx.Response(200, json={"data": []}))
    respx.get(
        f"{OR}/api/frontend/stats/tool-call-error-rate",
        params={"permaslug": "acme/model-b-20260101"},
    ).mock(return_value=httpx.Response(200, json={"data": []}))

    df = collect_tool_call_quality(["acme/model-a", "acme/model-b", "unknown/model"])

    # Only model-a contributes rows; unknown/model silently dropped (no permaslug).
    assert set(df["model"].unique()) == {"acme/model-a"}
    assert set(df["or_provider"].unique()) == {"Fireworks", "TinyProv"}

    high = df[df["or_provider"] == "Fireworks"].iloc[0]
    low = df[df["or_provider"] == "TinyProv"].iloc[0]
    assert math.isclose(high["tool_call_accuracy"], 96.0, rel_tol=1e-6)
    assert math.isnan(low["tool_call_accuracy"])          # below volume floor
    assert math.isclose(low["tool_call_error_pct"], 10.0, rel_tol=1e-6)
    assert low["tool_call_volume"] == 50


@respx.mock
def test_collect_respects_custom_min_volume() -> None:
    """Lowering the threshold should turn NaN accuracy into a real number."""
    respx.get(f"{OR}/api/frontend/models").mock(return_value=httpx.Response(200, json={"data": [
        {"slug": "acme/m", "permaslug": "acme/m-v1"},
    ]}))
    respx.get(
        f"{OR}/api/frontend/stats/endpoint",
        params={"permaslug": "acme/m-v1", "variant": "standard"},
    ).mock(return_value=httpx.Response(200, json={"data": [
        {"id": "ep1", "name": "Prov | acme/m-v1"},
    ]}))
    respx.get(
        f"{OR}/api/frontend/stats/tool-call-error-rate",
        params={"permaslug": "acme/m-v1"},
    ).mock(return_value=httpx.Response(200, json={"data": [
        {"x": "2026-04-20", "y": {"ep1": 3.0}, "volume": {"ep1": 200}},
    ]}))

    df_strict = collect_tool_call_quality(["acme/m"])           # default 1000 floor
    df_loose = collect_tool_call_quality(["acme/m"], min_volume=100)

    assert math.isnan(df_strict.iloc[0]["tool_call_accuracy"])
    assert math.isclose(df_loose.iloc[0]["tool_call_accuracy"], 97.0, rel_tol=1e-6)


def test_min_provider_volume_is_reasonable_default() -> None:
    """Sanity check — if someone bumps the constant, force them to notice."""
    assert MIN_PROVIDER_VOLUME == 1000


@respx.mock
def test_collect_collapses_duplicate_provider_variants() -> None:
    """Two endpoint UUIDs with the same provider prefix must merge into one row,
    volume-weighted, so the downstream merge into the public endpoints df
    doesn't fan out."""
    respx.get(f"{OR}/api/frontend/models").mock(return_value=httpx.Response(200, json={"data": [
        {"slug": "acme/m", "permaslug": "acme/m-v1"},
    ]}))
    respx.get(
        f"{OR}/api/frontend/stats/endpoint",
        params={"permaslug": "acme/m-v1", "variant": "standard"},
    ).mock(return_value=httpx.Response(200, json={"data": [
        {"id": "ep1", "name": "Anthropic | acme/m-v1"},
        {"id": "ep2", "name": "Anthropic | acme/m-v1 (1M ctx)"},
    ]}))
    respx.get(
        f"{OR}/api/frontend/stats/tool-call-error-rate",
        params={"permaslug": "acme/m-v1"},
    ).mock(return_value=httpx.Response(200, json={"data": [
        {"x": "2026-04-20",
         "y": {"ep1": 2.0, "ep2": 8.0},
         "volume": {"ep1": 4000, "ep2": 1000}},
    ]}))

    df = collect_tool_call_quality(["acme/m"])
    assert len(df) == 1
    row = df.iloc[0]
    assert row["or_provider"] == "Anthropic"
    assert row["tool_call_volume"] == 5000
    # Volume-weighted err: (2*4000 + 8*1000) / 5000 = 3.2 → accuracy 96.8
    assert math.isclose(row["tool_call_accuracy"], 96.8, rel_tol=1e-6)

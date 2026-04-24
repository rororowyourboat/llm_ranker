"""CLI entrypoint for llm-ranker."""
from __future__ import annotations

from pathlib import Path

import typer

from llm_ranker import dashboard


def build(
    output: Path = typer.Option(
        Path("dashboard.html"),
        "--output", "-o",
        help="Where to write the dashboard HTML.",
    ),
) -> None:
    """Fetch live OpenRouter + Aider data and write a single-file HTML dashboard."""
    dashboard.build(output)


def app() -> None:
    typer.run(build)


if __name__ == "__main__":
    app()

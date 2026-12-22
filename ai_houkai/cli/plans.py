"""Reading and writing the plan files of two-step commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

from ai_houkai.sidecar import write_json


def write_plan(path: Path, plan: dict[str, Any], next_step: str) -> None:
    write_json(path, plan)
    typer.echo(f"Wrote {path}. Review or edit it, then run: {next_step} {path}")


def read_plan(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise typer.BadParameter(f"cannot read {path}: {exc.strerror}")
    except ValueError as exc:
        raise typer.BadParameter(f"{path} is not valid JSON: {exc}")

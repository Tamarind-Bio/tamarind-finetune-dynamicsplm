"""Read the job's inputs on the platform and locally.

Scalar inputs arrive as environment variables named like the input (and in inputs.json for prediction jobs).
A single file input is staged under /app/inputs and its path is in the environment variable; it is NOT always in
inputs.json (tamarind-cli #56), so the environment and the staging directory are searched too.
"""

from __future__ import annotations

import glob
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

INPUTS_DIR = os.environ.get("TM_INPUTS_DIR", "/app/inputs")


def get_text(name: str, inputs: Mapping[str, Any] | None = None, default: str = "") -> str:
    """A scalar input as text: inputs.json first, then the environment variable, then `default`."""
    value = (inputs or {}).get(name)
    if value is None or str(value).strip() == "":
        value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip()


def resolve_file(name: str, inputs: Mapping[str, Any] | None = None, extensions: tuple[str, ...] = ()) -> Path | None:
    """The staged path of the file input `name`, or None when it was not supplied."""
    candidates: list[Path] = []
    for raw in ((inputs or {}).get(name), os.environ.get(name)):
        if isinstance(raw, str) and raw.strip():
            p = Path(raw.strip())
            candidates += [p, Path("/app") / p, Path(INPUTS_DIR) / p.name]
    for ext in extensions or ("*",):
        candidates += [Path(p) for p in sorted(glob.glob(os.path.join(INPUTS_DIR, f"{name}.{ext.lstrip('.')}")))]
    for p in candidates:
        if p.is_file():
            return p
    return None


def read_inputs_json(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    chosen = Path(path or os.environ.get("TAMARIND_INPUTS_FILE") or os.path.join(INPUTS_DIR, "inputs.json"))
    try:
        data = json.loads(chosen.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def resolve_file_list(name: str, inputs: Mapping[str, Any] | None = None) -> list[Path]:
    """The staged paths of a list-of-files input (`"list": true`): inputs.json, else the environment (a JSON list),
    else every file under <inputs dir>/<name>/."""
    raw: Any = (inputs or {}).get(name)
    if raw in (None, "", []):
        raw = os.environ.get(name)
    items: list[str] = []
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            items = [str(x) for x in parsed] if isinstance(parsed, list) else [raw]
        except ValueError:
            items = [raw]
    elif isinstance(raw, list):
        items = [str(x) for x in raw]
    paths = []
    for item in items:
        p = Path(item)
        for candidate in (p, Path("/app") / p, Path(INPUTS_DIR) / name / p.name):
            if candidate.is_file():
                paths.append(candidate)
                break
    if not paths:
        paths = sorted(p for p in Path(INPUTS_DIR, name).glob("*") if p.is_file())
    return paths

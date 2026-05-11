"""Summary aggregation helpers."""

from __future__ import annotations

import json
from pathlib import Path


def collect_summaries(root: str | Path) -> list[dict]:
    rows = []
    for path in Path(root).glob("**/summary.json"):
        row = json.loads(path.read_text())
        row["summary_path"] = str(path)
        rows.append(row)
    return rows


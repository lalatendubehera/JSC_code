# created by Dr. Lalatendu Behera
"""Minimal CSV helpers (standard library only)."""

from __future__ import annotations

import csv
import os
from typing import Dict, Iterable, List


def write_rows(path: str, rows: List[Dict], fields: Iterable[str] | None = None) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def read_rows(path: str) -> List[Dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

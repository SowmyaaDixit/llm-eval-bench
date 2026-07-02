"""Dataset ingestion: JSONL / CSV -> list[EvalRecord]."""
from __future__ import annotations
import csv, json
from pathlib import Path
from .schema import EvalRecord


def load_dataset(path: str | Path) -> list[EvalRecord]:
    path = Path(path)
    if path.suffix == ".jsonl":
        return _load_jsonl(path)
    if path.suffix == ".csv":
        return _load_csv(path)
    raise ValueError(f"Unsupported dataset format: {path.suffix} (use .jsonl or .csv)")


def _load_jsonl(path: Path) -> list[EvalRecord]:
    records = []
    with path.open() as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append(EvalRecord(
                id=str(obj.get("id", i)), prompt=obj["prompt"],
                reference=obj["reference"], metadata=obj.get("metadata", {})))
    return records


def _load_csv(path: Path) -> list[EvalRecord]:
    records = []
    with path.open() as f:
        for i, row in enumerate(csv.DictReader(f)):
            records.append(EvalRecord(id=str(row.get("id", i)),
                prompt=row["prompt"], reference=row["reference"], metadata={}))
    return records

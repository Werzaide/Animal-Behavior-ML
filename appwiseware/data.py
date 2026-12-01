"""Read and split the semicolon-delimited sensor recordings."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASSES = {1: "Eating", 2: "Moving", 3: "Standing", 6: "Ruminating", 7: "Laying down"}
SIGNALS = ("AccX", "AccY", "AccZ")


@dataclass(frozen=True)
class Recording:
    source: Path
    timestamps: np.ndarray
    acceleration: np.ndarray
    labels: np.ndarray


def _header(reader):
    for row in reader:
        fields = [v.strip().rstrip(',').lower() for v in row]
        if {"timestamp", "accx", "accy", "accz"} <= set(fields):
            return row, fields
    raise ValueError("CSV sem cabeçalho timestamp/AccX/AccY/AccZ.")


def _label_index(fields, label_column):
    if label_column == "expected":
        matches = [i for i, v in enumerate(fields) if v in {"expected", "expected outcome", "expected:"}]
    elif label_column == "class":
        matches = [i for i, v in enumerate(fields) if v == "class"]
    else:
        raise ValueError("A coluna deve ser 'class' ou 'expected'.")
    if len(matches) != 1:
        raise ValueError(f"Coluna de classes ausente ou ambígua: {label_column}")
    return matches[0]


def read_recording(path: str | Path, label_column: str = "expected") -> Recording:
    path = Path(path).resolve()
    timestamps, values, labels = [], [], []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=";")
        _, fields = _header(reader)
        indexes = [fields.index(s.lower()) for s in SIGNALS]
        t_index = fields.index("timestamp")
        l_index = _label_index(fields, label_column)
        for row in reader:
            if not any(v.strip() for v in row):
                continue
            try:
                timestamp = int(row[t_index])
                xyz = [float(row[i]) for i in indexes]
                label = int(row[l_index])
                if not np.isfinite(xyz).all():
                    raise ValueError("non-finite signal")
            except (IndexError, ValueError) as exc:
                raise ValueError(f"{path.name}, linha {reader.line_num}: registo inválido.") from exc
            timestamps.append(timestamp)
            values.append(xyz)
            labels.append(label)
    if not values:
        raise ValueError(f"{path.name}: sem dados.")
    return Recording(path, np.asarray(timestamps, dtype=np.int64), np.asarray(values, dtype=float), np.asarray(labels, dtype=int))


def split_csv(path: str | Path, output: str | Path, label_column: str = "expected") -> list[Path]:
    """Export supported classes, preserving the original CSV columns and order."""
    path, output = Path(path).resolve(), Path(output).resolve()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=";")
        header, fields = _header(reader)
        index = _label_index(fields, label_column)
        grouped = {label: [] for label in CLASSES}
        for row in reader:
            if not any(v.strip() for v in row):
                continue
            try:
                label = int(row[index])
            except (IndexError, ValueError) as exc:
                raise ValueError(f"{path.name}, linha {reader.line_num}: classe inválida.") from exc
            if label in grouped:
                grouped[label].append(row)
    output.mkdir(parents=True, exist_ok=True)
    targets = [(output / f"{path.stem}.{label}.csv", rows) for label, rows in grouped.items() if rows]
    if any(target.exists() for target, _ in targets):
        raise FileExistsError("Já existem CSV de saída. Escolhe outra pasta para não sobrescrever.")
    for target, rows in targets:
        with target.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter=";")
            writer.writerow(header)
            writer.writerows(rows)
    return [target for target, _ in targets]

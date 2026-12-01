"""Create contiguous labelled windows and extract the original 49 features."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import CLASSES, Recording

SIGNAL_NAMES = ("x", "y", "z", "magnitude", "dx", "dy", "dz")
STAT_NAMES = ("min", "max", "mean", "rms", "std", "skew", "kurtosis")
FEATURE_NAMES = tuple(f"{stat}_{signal}" for stat in STAT_NAMES for signal in SIGNAL_NAMES)


@dataclass(frozen=True)
class Window:
    source: Path
    label: int
    start: int
    values: np.ndarray


def create_windows(recording: Recording, seconds: float = 2, sample_rate: float = 20) -> list[Window]:
    if not np.isfinite([seconds, sample_rate]).all() or seconds <= 0 or sample_rate <= 0:
        raise ValueError("Duração e frequência devem ser positivas e finitas.")
    count = round(seconds * sample_rate)
    if count < 2:
        raise ValueError("Cada janela precisa de pelo menos duas amostras.")
    timestamps, labels = recording.timestamps, recording.labels
    delta = np.diff(timestamps)
    # A new segment starts when the label changes or a recording has a time discontinuity.
    breaks = np.flatnonzero((labels[1:] != labels[:-1]) | (delta < 0) | (delta > 3 * 1000 / sample_rate)) + 1
    bounds = np.r_[0, breaks, len(labels)]
    windows = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        label = int(labels[start])
        if label not in CLASSES:
            continue
        for i in range(int(start), int(end) - count + 1, count):
            xyz = recording.acceleration[i:i + count]
            magnitude = np.linalg.norm(xyz, axis=1)
            # Original project used a fixed 50 ms interval at 20 Hz.
            derivative = np.diff(xyz, axis=0, prepend=xyz[:1]) / (1000 / sample_rate)
            values = np.column_stack((xyz, magnitude, derivative))
            windows.append(Window(recording.source, label, int(timestamps[i]), values))
    return windows


def extract_features(window: Window) -> np.ndarray:
    data = np.asarray(window.values, dtype=float)
    if data.ndim != 2 or data.shape[1] != 7 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError("Janela inválida: esperadas sete colunas finitas.")
    mean = np.mean(data, axis=0)
    centered = data - mean
    std = np.std(data, axis=0)
    normalized = np.divide(centered, std, out=np.zeros_like(centered), where=std > 0)
    skew = np.mean(normalized ** 3, axis=0)
    kurtosis = np.where(std > 0, np.mean(normalized ** 4, axis=0) - 3, 0)
    result = np.concatenate((data.min(0), data.max(0), mean, np.sqrt(np.mean(data ** 2, axis=0)), std, skew, kurtosis))
    if not np.isfinite(result).all():
        raise ValueError("As características calculadas não são finitas.")
    return result

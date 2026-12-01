"""Train a Keras neural network or a lightweight Random Forest baseline."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from .data import CLASSES
from .features import FEATURE_NAMES, Window, extract_features


@dataclass(frozen=True)
class TrainingConfig:
    seconds: float = 2
    sample_rate: float = 20
    train_fraction: float = .7
    epochs: int = 100
    batch_size: int = 50
    learning_rate: float = .0001
    seed: int = 42
    backend: str = "keras"
    split: str = "recording"
    label_column: str = "expected"

    def validate(self):
        if not np.isfinite([self.seconds, self.sample_rate, self.train_fraction, self.learning_rate]).all():
            raise ValueError("Parâmetros numéricos devem ser finitos.")
        if self.seconds <= 0 or self.sample_rate <= 0 or not 0 < self.train_fraction < 1:
            raise ValueError("Duração/frequência positivas e treino entre 0 e 100%.")
        if self.epochs < 1 or self.batch_size < 1 or not 0 < self.learning_rate <= 1:
            raise ValueError("Épocas e lote positivos; learning rate entre 0 e 1.")
        if self.backend not in {"keras", "forest"} or self.split not in {"recording", "chronological"} or self.label_column not in {"expected", "class"}:
            raise ValueError("Configuração inválida.")


def partition(windows: list[Window], config: TrainingConfig):
    config.validate()
    groups = defaultdict(list)
    for window in windows:
        key = window.source if config.split == "recording" else (window.source, window.label)
        groups[key].append(window)
    if config.split == "recording":
        keys = sorted(groups)
        if len(keys) < 2:
            raise ValueError("A divisão por gravação exige pelo menos dois CSV independentes. Para um único CSV, escolhe chronological.")
        rng = np.random.default_rng(config.seed)
        n = max(1, min(len(keys) - 1, round(len(keys) * config.train_fraction)))
        # Find a seeded group split with all five classes in the training data.
        for _ in range(100):
            order = rng.permutation(len(keys))
            train = [w for i in order[:n] for w in groups[keys[i]]]
            test = [w for i in order[n:] for w in groups[keys[i]]]
            if {w.label for w in train} == set(CLASSES) and {w.label for w in test} <= set(CLASSES):
                break
        else:
            raise ValueError("Não foi encontrada uma divisão por gravação com todas as classes no treino.")
    else:
        train, test = [], []
        for group in groups.values():
            group = sorted(group, key=lambda w: w.start)
            n = max(1, min(len(group) - 1, round(len(group) * config.train_fraction)))
            train.extend(group[:n])
            test.extend(group[n:])
    if not test or {w.label for w in train} != set(CLASSES):
        raise ValueError("São necessárias as cinco classes no treino e pelo menos uma janela de teste.")
    return train, test


def train(windows: list[Window], config: TrainingConfig, output: str | Path = "artifacts") -> Path:
    config.validate()
    train_windows, test_windows = partition(windows, config)
    x_train = np.stack([extract_features(w) for w in train_windows])
    x_test = np.stack([extract_features(w) for w in test_windows])
    y_train = np.array([w.label for w in train_windows])
    y_test = np.array([w.label for w in test_windows])
    labels = list(CLASSES)
    run = Path(output) / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    # A forest provides a baseline and train-only feature importance.
    forest = RandomForestClassifier(n_estimators=100, random_state=config.seed, n_jobs=-1)
    forest.fit(x_train, y_train)
    if config.backend == "keras":
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError("Instala o extra de treino: pip install '.[ml]'") from exc
        tf.keras.utils.set_random_seed(config.seed)
        normalize = tf.keras.layers.Normalization()
        normalize.adapt(x_train.astype("float32"))
        model = tf.keras.Sequential([tf.keras.Input(shape=(len(FEATURE_NAMES),)), normalize, tf.keras.layers.Dense(170, activation="relu"), tf.keras.layers.Dense(len(labels), activation="softmax")])
        model.compile(optimizer=tf.keras.optimizers.Adam(config.learning_rate), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        run.mkdir(parents=True, exist_ok=False)
        model.fit(x_train, np.searchsorted(labels, y_train), epochs=config.epochs, batch_size=config.batch_size, verbose=0, callbacks=[tf.keras.callbacks.TensorBoard(log_dir=str(run / "logs"))])
        predictions = np.asarray(labels)[model.predict(x_test, verbose=0).argmax(axis=1)]
        model.save(run / "model.keras")
    else:
        import joblib
        run.mkdir(parents=True, exist_ok=False)
        predictions = forest.predict(x_test)
        joblib.dump(forest, run / "model.joblib")
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    report = {"config": asdict(config), "classes": CLASSES, "feature_names": FEATURE_NAMES,
              "train_windows": len(train_windows), "test_windows": len(test_windows),
              "train_recordings": len({w.source for w in train_windows}), "test_recordings": len({w.source for w in test_windows}),
              "accuracy": accuracy_score(y_test, predictions), "classification_report": classification_report(y_test, predictions, labels=labels, target_names=list(CLASSES.values()), zero_division=0, output_dict=True),
              "confusion_matrix": matrix.tolist(), "forest_feature_importance": dict(zip(FEATURE_NAMES, forest.feature_importances_.tolist()))}
    (run / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    from matplotlib.figure import Figure
    from sklearn.metrics import ConfusionMatrixDisplay
    fig = Figure(figsize=(7, 6), layout="constrained")
    ConfusionMatrixDisplay(matrix, display_labels=list(CLASSES.values())).plot(ax=fig.subplots(), xticks_rotation=35, colorbar=False)
    fig.savefig(run / "confusion_matrix.png", dpi=140)
    fig = Figure(figsize=(8, 5), layout="constrained")
    top = sorted(report["forest_feature_importance"].items(), key=lambda item: item[1])[-12:]
    ax = fig.subplots()
    ax.barh([name for name, _ in top], [value for _, value in top])
    ax.set_title("Random Forest · importância no treino")
    fig.savefig(run / "feature_importance.png", dpi=140)
    return run

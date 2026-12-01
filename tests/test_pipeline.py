import csv
import json
from pathlib import Path

import numpy as np
import pytest

from appwiseware.data import CLASSES, read_recording, split_csv
from appwiseware.features import FEATURE_NAMES, create_windows, extract_features
from appwiseware.training import TrainingConfig, partition, train


def make_csv(path, labels, gap_at=None, different=False):
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle, delimiter=';')
        writer.writerow(['metadata']); writer.writerow([])
        writer.writerow(['timestamp','AccX','AccY','AccZ','class','expected outcome'])
        for i, label in enumerate(labels):
            writer.writerow([i*50 + (1000 if gap_at is not None and i >= gap_at else 0), label*10, 2, 3, 7 if different else label, label])
    return path


def test_read_label_and_export(tmp_path):
    path = make_csv(tmp_path/'input.csv', [1]*40+[0]*40+[2]*40, different=True)
    assert set(read_recording(path).labels) == {0, 1, 2}
    assert set(read_recording(path, 'class').labels) == {7}
    files = split_csv(path, tmp_path/'out')
    assert len(files) == 2
    assert set(read_recording(files[0]).labels) == {1}
    with pytest.raises(FileExistsError):
        split_csv(path, tmp_path/'out')


def test_window_boundaries_and_finite_statistics(tmp_path):
    path = make_csv(tmp_path/'input.csv', [1]*60+[2]*40+[0]*40, gap_at=30)
    windows = create_windows(read_recording(path))
    assert [w.label for w in windows] == [2]
    assert windows[0].values.shape == (40, 7)
    features = extract_features(windows[0])
    assert len(features) == len(FEATURE_NAMES) == 49
    assert np.isfinite(features).all()
    assert np.all(windows[0].values[0, 4:] == 0)


def test_invalid_csv(tmp_path):
    path = tmp_path/'bad.csv'; path.write_text('foo;bar\n')
    with pytest.raises(ValueError):
        read_recording(path)
    path.write_text('timestamp;AccX;AccY;AccZ;class\n1;nan;2;3;1\n')
    with pytest.raises(ValueError):
        read_recording(path, 'class')


def test_training_and_group_isolation(tmp_path):
    windows = []
    for i in range(3):
        path = make_csv(tmp_path/f'rec{i}.csv', [label for label in CLASSES for _ in range(80)])
        windows.extend(create_windows(read_recording(path)))
    config = TrainingConfig(backend='forest')
    a, b = partition(windows, config)
    assert not {w.source for w in a} & {w.source for w in b}
    assert len(a)+len(b) == len(windows)
    out = train(windows, config, tmp_path/'runs')
    report = json.loads((out/'metrics.json').read_text())
    assert len(report['confusion_matrix']) == 5
    assert 0 <= report['accuracy'] <= 1
    assert (out/'model.joblib').exists()
    assert (out/'confusion_matrix.png').exists()
    assert (out/'feature_importance.png').exists()


def test_single_recording_requires_explicit_split(tmp_path):
    path = make_csv(tmp_path/'one.csv', [label for label in CLASSES for _ in range(80)])
    windows = create_windows(read_recording(path))
    with pytest.raises(ValueError):
        partition(windows, TrainingConfig())
    a, b = partition(windows, TrainingConfig(split='chronological'))
    assert len(a) == len(b) == 5
    with pytest.raises(ValueError):
        create_windows(read_recording(path), 0)

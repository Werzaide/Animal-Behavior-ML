# Demo data

`sample_recording.csv` contains 400 rows selected from one original cattle pilot recording: 80 contiguous samples per behavior class (1, 2, 3, 6, 7). The acceleration values and labels are preserved; timestamps are rebased within segments, with a 1-second separation between segments. Names, original dates and other metadata are removed. This is a demonstration subset, not a full recording or a representative evaluation dataset.

For this file, use the chronological split and Random Forest. Generate synthetic recordings with `python examples/generate_demo.py` to demonstrate the recording-level split. Other CSV files in this folder are ignored by Git.

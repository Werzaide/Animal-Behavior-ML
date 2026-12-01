"""Command-line interface; the GUI and TensorFlow are optional imports."""
import argparse
from pathlib import Path

from .data import CLASSES, read_recording, split_csv
from .features import create_windows


def main(argv=None):
    parser = argparse.ArgumentParser(prog="appwiseware", description="Animal behaviour classification")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("gui", help="Open desktop application")
    split = commands.add_parser("split", help="Export CSV by class")
    split.add_argument("csv", type=Path)
    split.add_argument("--output", type=Path, default=Path("data/split"))
    for name in ("inspect", "train"):
        cmd = commands.add_parser(name)
        cmd.add_argument("csv", type=Path, nargs="+")
        cmd.add_argument("--seconds", type=float, default=2)
        cmd.add_argument("--sample-rate", type=float, default=20)
    for cmd in (split, commands.choices["inspect"], commands.choices["train"]):
        cmd.add_argument("--label-column", choices=["expected", "class"], default="expected")
    fit = commands.choices["train"]
    fit.add_argument("--backend", choices=["keras", "forest"], default="keras")
    fit.add_argument("--split", choices=["recording", "chronological"], default="recording")
    fit.add_argument("--train-fraction", type=float, default=.7)
    fit.add_argument("--epochs", type=int, default=100)
    fit.add_argument("--batch-size", type=int, default=50)
    fit.add_argument("--learning-rate", type=float, default=.0001)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)
    try:
        if args.command == "gui":
            from .gui import main as gui_main
            return gui_main()
        if args.command == "split":
            for path in split_csv(args.csv, args.output, args.label_column):
                print(path)
            return 0
        windows = [w for path in dict.fromkeys(p.resolve() for p in args.csv) for w in create_windows(read_recording(path, args.label_column), args.seconds, args.sample_rate)]
        if args.command == "inspect":
            for label, name in CLASSES.items():
                print(f"{label} {name}: {sum(w.label == label for w in windows)} windows")
        else:
            from .training import TrainingConfig, train
            config = TrainingConfig(**{k: getattr(args, k) for k in TrainingConfig.__dataclass_fields__})
            print(train(windows, config, args.output))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Erro: {exc}\n")

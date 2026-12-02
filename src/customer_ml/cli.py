"""Command line entry points for the local scoring workflow."""

import argparse
import os
from pathlib import Path

# Set bounded defaults before numerical libraries create their thread pools.
for variable, count in (
    ("POLARS_MAX_THREADS", "4"),
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
):
    os.environ.setdefault(variable, count)

from customer_ml.artifacts import (  # noqa: E402
    digest,
    read_events,
    read_json,
    write_events,
)
from customer_ml.config import load_config  # noqa: E402
from customer_ml.generate import generate  # noqa: E402
from customer_ml.reproduce import ABS_TOL, REL_TOL, compare_runs  # noqa: E402
from customer_ml.run import demo, train  # noqa: E402
from customer_ml.score import write_score_bundle  # noqa: E402


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, destination in (
        ("demo", "artifacts"),
        ("generate", "artifacts/generated"),
        ("train", "artifacts/models"),
    ):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
        command.add_argument("--profile", default="demo", choices=["demo", "ci"])
        command.add_argument("--output", type=Path, default=Path(destination))
        if name == "train":
            command.add_argument("--input", type=Path, required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--model", type=Path, required=True)
    score = commands.add_parser("score")
    score.add_argument("--model", type=Path, required=True)
    score.add_argument("--input", type=Path, required=True)
    score.add_argument("--months", type=int, nargs="+", required=True)
    score.add_argument("--output", type=Path, default=Path("artifacts/scores"))
    compare = commands.add_parser("compare")
    compare.add_argument("first", type=Path)
    compare.add_argument("second", type=Path)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if args.command in ("demo", "generate", "train"):
        config = load_config(args.config, args.profile)
    if args.command == "demo":
        summary = demo(args.output, config)
        print(summary.resolve())
    elif args.command == "generate":
        write_events(args.output, generate(config), config)
        print((args.output / "generation-manifest.json").resolve())
    elif args.command == "train":
        tables, manifest = read_events(args.input, config)
        print(train(args.output, tables, config, manifest).resolve())
    elif args.command == "evaluate":
        evaluation = (args.model / "evaluation.json").read_bytes()
        manifest = read_json(args.model / "model-manifest.json")
        if digest(evaluation) != manifest["evaluation_sha256"]:
            raise ValueError("Saved evaluation integrity check failed")
        print(evaluation.decode(), end="")
    elif args.command == "score":
        manifest = read_json(args.model / "model-manifest.json")
        tables, inputs = read_events(args.input, manifest["resolved_config"])
        print(write_score_bundle(args.output, args.model, tables, inputs, args.months).resolve())
    elif args.command == "compare":
        compare_runs(args.first, args.second)
        print(f"Seeded runs match (absolute tolerance {ABS_TOL}, relative tolerance {REL_TOL})")


if __name__ == "__main__":
    main()

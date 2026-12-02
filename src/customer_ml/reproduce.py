"""Check two clean demo runs under documented numerical tolerances."""

from math import isclose
from pathlib import Path

from polars.testing import assert_frame_equal

from customer_ml.artifacts import read_json
from customer_ml.config import TASKS
from customer_ml.score import load_score_bundle

ABS_TOL = 1e-8
REL_TOL = 1e-10


def compare_values(left, right, path: str) -> None:
    if isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys():
        for key in left:
            compare_values(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        for index, (first, second) in enumerate(zip(left, right, strict=True)):
            compare_values(first, second, f"{path}[{index}]")
    elif isinstance(left, float) and isinstance(right, float):
        if not isclose(left, right, rel_tol=REL_TOL, abs_tol=ABS_TOL):
            raise ValueError(f"{path}: {left} differs from {right}")
    elif type(left) is not type(right) or left != right:
        raise ValueError(f"{path}: {left!r} differs from {right!r}")


def compare_runs(left: Path, right: Path) -> None:
    first = read_json(left)
    second = read_json(right)
    keys = (
        "status",
        "config_sha256",
        "data_sha256",
        "source_sha256",
        "runtime",
        "resolved_config",
        "model_version",
        "score_version",
        "decision_examples",
    )
    for key in keys:
        compare_values(first[key], second[key], key)
    if first["status"] != "complete":
        raise ValueError("Both runs must be complete")
    compare_values(
        read_json(left.parent / first["paths"]["evaluation"]),
        read_json(right.parent / second["paths"]["evaluation"]),
        "evaluation",
    )
    a, _ = load_score_bundle(left.parent / first["paths"]["scores"])
    b, _ = load_score_bundle(right.parent / second["paths"]["scores"])
    for task in TASKS:
        assert_frame_equal(a[task], b[task], rel_tol=REL_TOL, abs_tol=ABS_TOL)

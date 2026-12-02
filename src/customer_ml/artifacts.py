"""Artifact fingerprints and atomic local publication."""

import errno
import json
import os
import platform
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import polars as pl

from customer_ml.config import month_end
from customer_ml.generate import GENERATOR_VERSION
from customer_ml.schema import SCHEMAS, validate_events


def digest(payload: bytes) -> str:
    return sha256(payload).hexdigest()


def json_bytes(data: dict) -> bytes:
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, data: dict) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(json_bytes(data))
            handle.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def runtime() -> dict:
    packages = ("joblib", "lightgbm", "numpy", "polars", "scikit-learn", "scipy", "streamlit")
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()}-{platform.machine()}",
        "packages": {name: version(name) for name in packages},
    }


def source_hash() -> str:
    return digest(
        json_bytes(
            {file.name: digest(file.read_bytes()) for file in Path(__file__).parent.glob("*.py")}
        )
    )


@contextmanager
def publish(
    destination: Path, manifest_name: str, reuse: Callable[[Path], None] | None = None
) -> Iterator[Path]:
    """Publish a complete immutable directory, or verify its existing manifest."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".staging-", dir=destination.parent) as temp:
        stage = Path(temp) / "complete"
        stage.mkdir()
        yield stage
        manifest = (stage / manifest_name).read_bytes()
        try:
            stage.rename(destination)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            if reuse is not None:
                reuse(destination)
                return
            existing = destination / manifest_name
            if not existing.is_file() or existing.read_bytes() != manifest:
                raise
            for source in stage.rglob("*"):
                if source.is_file():
                    published = destination / source.relative_to(stage)
                    if source.read_bytes() != published.read_bytes():
                        raise ValueError(f"Existing immutable artifact differs: {published}")


def write_events(destination: Path, tables: dict[str, pl.DataFrame], config: dict) -> dict:
    cutoff = month_end(config, config["months"])
    validate_events(tables, cutoff, config["delay_buffer_days"])
    with publish(destination, "generation-manifest.json") as stage:
        inputs = {}
        for name, table in sorted(tables.items()):
            ordered = table.sort("event_id")
            path = stage / f"{name}.parquet"
            ordered.write_parquet(path)
            inputs[name] = {
                "rows": table.height,
                "schema": {key: str(dtype) for key, dtype in table.schema.items()},
                "logical_sha256": digest(ordered.write_csv().encode()),
                "parquet_sha256": digest(path.read_bytes()),
                "beyond_cutoff": table.filter(pl.col("available_at") > cutoff).height,
                "delayed_rows": table.filter(pl.col("available_at") > pl.col("event_at")).height,
                "max_delay_days": (
                    (table["available_at"] - table["event_at"]).dt.total_days().max()
                ),
            }
        identity = {name: entry["logical_sha256"] for name, entry in inputs.items()}
        manifest = {
            "generator_version": GENERATOR_VERSION,
            "synthetic": True,
            "availability_cutoff": str(cutoff),
            "resolved_config": config,
            "config_sha256": digest(json_bytes(config)),
            "data_sha256": digest(json_bytes(identity)),
            "tables": inputs,
        }
        write_json(stage / "generation-manifest.json", manifest)
    return manifest


def read_events(directory: Path, config: dict) -> tuple[dict[str, pl.DataFrame], dict]:
    manifest = read_json(directory / "generation-manifest.json")
    cutoff = month_end(config, config["months"])
    if manifest["availability_cutoff"] != str(cutoff) or manifest["synthetic"] is not True:
        raise ValueError("Synthetic event bundle has a mismatched availability cutoff")
    tables = {}
    identity = {}
    for name in SCHEMAS:
        path = directory / f"{name}.parquet"
        entry = manifest["tables"][name]
        if digest(path.read_bytes()) != entry["parquet_sha256"]:
            raise ValueError(f"Input integrity check failed for {path.name}")
        tables[name] = pl.read_parquet(path).sort("event_id")
        identity[name] = digest(tables[name].write_csv().encode())
        if identity[name] != entry["logical_sha256"] or tables[name].height != entry["rows"]:
            raise ValueError(f"Input content check failed for {path.name}")
    if digest(json_bytes(identity)) != manifest["data_sha256"]:
        raise ValueError("Input bundle fingerprint does not match")
    validate_events(tables, cutoff, config["delay_buffer_days"])
    return tables, manifest

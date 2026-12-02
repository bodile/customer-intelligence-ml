from pathlib import Path

import pytest

from customer_ml.config import load_config
from customer_ml.run import demo

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return load_config(PROJECT / "configs/demo.yaml", "ci")


@pytest.fixture(scope="session")
def ci_run(tmp_path_factory):
    config = load_config(PROJECT / "configs/demo.yaml", "ci")
    return demo(tmp_path_factory.mktemp("ci-profile"), config)

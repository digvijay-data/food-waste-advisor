import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from foodwaste.data import generate_dataset  # noqa: E402
from foodwaste.features import add_features, model_frame  # noqa: E402
from foodwaste.model import DemandModel, split  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    return generate_dataset(seed=123)


@pytest.fixture(scope="session")
def featured(raw):
    return model_frame(add_features(raw))


@pytest.fixture(scope="session")
def fitted(featured):
    train, valid, test = split(featured)
    return DemandModel().fit(train, valid), test

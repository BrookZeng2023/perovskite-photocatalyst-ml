import os
import sys
import warnings

import pytest

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def dataset():
    """The processed dataset, loaded once per test session.

    Skips (rather than fails) if the raw data has not been downloaded and there
    is no network, so the pure-logic tests still run in an offline checkout.
    """
    from perovskite_ml import data as dataio

    try:
        return dataio.load_processed()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip("dataset unavailable: {}".format(exc))

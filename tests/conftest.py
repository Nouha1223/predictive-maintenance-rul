import numpy as np
import pandas as pd
import pytest

from rul.config import COLUMNS


def make_engines(n_units=6, seed=0, run_to_failure=True):
    """Small synthetic C-MAPSS-like dataset: sensors drift as the engine degrades."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_units + 1):
        life = int(rng.integers(60, 120))
        last = life if run_to_failure else int(rng.integers(20, life))
        for c in range(1, last + 1):
            wear = c / life
            sensors = [642 + 5 * wear ** 2 + rng.normal(0, 0.3) for _ in range(21)]
            rows.append([u, c, 0.0, 0.0, 100.0] + sensors)
    return pd.DataFrame(rows, columns=COLUMNS)


@pytest.fixture
def engines():
    return make_engines()

import numpy as np

from rul.features import add_features, feature_columns, last_cycle


def test_no_missing_values(engines):
    feats = add_features(engines)
    assert not feats[feature_columns()].isna().any().any()


def test_features_do_not_leak_between_engines(engines):
    """The first cycle of an engine must not use values of the previous engine."""
    feats = add_features(engines)
    first = feats[feats["cycle"] == 1]
    assert np.allclose(first["s2_mean"], first["s2"])
    assert (first["s2_slope"] == 0).all()


def test_features_do_not_use_the_future(engines):
    """Features at cycle t must be identical whether or not later cycles exist."""
    full = add_features(engines)
    cut = add_features(engines[engines["cycle"] <= 30])
    a = full[full["cycle"] == 30].set_index("unit")[feature_columns()]
    b = cut[cut["cycle"] == 30].set_index("unit")[feature_columns()]
    assert np.allclose(a.values, b.values)


def test_last_cycle_one_row_per_engine(engines):
    assert len(last_cycle(engines)) == engines["unit"].nunique()

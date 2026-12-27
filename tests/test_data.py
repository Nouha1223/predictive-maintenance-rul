from rul.data import add_rul


def test_rul_is_zero_at_failure(engines):
    df = add_rul(engines, cap=None)
    last = df.sort_values("cycle").groupby("unit").tail(1)
    assert (last["RUL"] == 0).all()


def test_rul_decreases_by_one_each_cycle(engines):
    df = add_rul(engines, cap=None).sort_values(["unit", "cycle"])
    assert (df.groupby("unit")["RUL"].diff().dropna() == -1).all()


def test_rul_is_capped(engines):
    assert add_rul(engines, cap=30)["RUL"].max() == 30

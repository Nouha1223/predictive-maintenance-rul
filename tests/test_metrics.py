import pytest

from rul.metrics import nasa_score, rmse


def test_rmse_perfect_prediction():
    assert rmse([10, 20], [10, 20]) == 0


def test_nasa_score_penalises_late_more_than_early():
    early = nasa_score([50], [40])   # predicted failure 10 cycles too early
    late = nasa_score([50], [60])    # predicted failure 10 cycles too late
    assert late > early > 0


@pytest.mark.parametrize("d", [-5, 5])
def test_nasa_score_zero_when_perfect(d):
    assert nasa_score([d + 50], [d + 50]) == 0

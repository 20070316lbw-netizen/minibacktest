from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from minibacktest.factors import (
    channel_position_rank,
    kbar_upper_shadow,
    momentum,
    relative_volume,
    reversal,
)
from minibacktest.market_data import MarketData


@pytest.fixture
def close() -> pd.DataFrame:
    return pd.DataFrame(
        {"A": [10.0, 11.0, 12.0, 14.0, 13.0], "B": [20.0, 19.0, 18.0, 16.0, 15.0]},
        index=pd.bdate_range("2024-01-01", periods=5),
    )


def test_momentum_and_reversal(close):
    data = MarketData(close)
    mom = momentum(data, window=2)
    pd.testing.assert_frame_equal(reversal(data, window=2), -mom)
    assert mom.iloc[:3].isna().all().all()
    assert mom.iloc[3, 0] == pytest.approx(12 / 10 - 1)


@pytest.mark.parametrize("window", [-1, 0, 1.5, True])
def test_invalid_window(close, window):
    with pytest.raises(ValueError, match="正整数"):
        momentum(MarketData(close), window=window)


def test_kbar_upper_shadow_uses_previous_day(close):
    fields = {"open": close - 1, "high": close + 3}
    values = kbar_upper_shadow(MarketData(close, lambda: fields))
    assert values.iloc[0].isna().all()
    assert values.iloc[1, 0] == pytest.approx(3 / 9)


def test_volume_uses_full_trailing_window(close):
    volume = close * 100
    values = relative_volume(MarketData(close, lambda: {"volume": volume}), window=3)
    assert values.iloc[:3].isna().all().all()
    assert values.iloc[3, 0] == pytest.approx(1200 / 1100)


def test_channel_rank_preserves_missing_values(close):
    close["C"] = np.nan
    values = channel_position_rank(MarketData(close), window=3)
    assert values.iloc[3, 0] == 1.0
    assert values.iloc[3, 1] == 0.5
    assert values["C"].isna().all()


@pytest.mark.parametrize("factor,params", [(momentum, {"window": 2}), (kbar_upper_shadow, {})])
def test_current_prices_do_not_change_the_current_factor(close, factor, params):
    def data(price):
        return MarketData(price, lambda: {"open": price - 1, "high": price + 3})

    changed = close.copy()
    changed.iloc[-1] *= 100
    pd.testing.assert_frame_equal(factor(data(close), **params), factor(data(changed), **params))

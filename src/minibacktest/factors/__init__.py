"""可直接调用的量价因子。第 t 行只用 t-1 及更早的行情。"""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd

from minibacktest.market_data import MarketData


def _positive_window(window: int) -> int:
    if isinstance(window, bool) or not isinstance(window, Integral) or window < 1:
        raise ValueError("window 必须为正整数（交易日数）")
    return int(window)


def _rank(values: pd.DataFrame) -> pd.DataFrame:
    return values.replace([np.inf, -np.inf], np.nan).rank(axis=1, pct=True)


def momentum(data: MarketData, *, window: int) -> pd.DataFrame:
    """截至前一日的 window 日收益率。"""
    close = data.close.shift(1)
    return close.div(close.shift(_positive_window(window))).sub(1)


def reversal(data: MarketData, *, window: int) -> pd.DataFrame:
    """截至前一日的 window 日收益率取负。"""
    return -momentum(data, window=window)


def ma_deviation_rank(data: MarketData, *, window: int) -> pd.DataFrame:
    """收盘价相对滚动均价的偏离，按截面做百分位排名。"""
    close = data.close.shift(1)
    mean = close.rolling(_positive_window(window)).mean()
    return _rank(close.div(mean).sub(1))


def channel_position_rank(data: MarketData, *, window: int) -> pd.DataFrame:
    """收盘价在滚动最高、最低收盘价区间的位置，按截面做百分位排名。"""
    close = data.close.shift(1)
    rolling = close.rolling(_positive_window(window))
    floor, ceiling = rolling.min(), rolling.max()
    return _rank((close - floor) / (ceiling - floor))


def vol_adjusted_momentum(data: MarketData, *, window: int, vol_window: int) -> pd.DataFrame:
    """动量除以历史波动率，按截面做百分位排名。"""
    return _rank(momentum(data, window=window) / realized_volatility(data, window=vol_window))


def realized_volatility(data: MarketData, *, window: int) -> pd.DataFrame:
    """截至前一日的单日收益率滚动标准差。"""
    returns = data.close.pct_change(fill_method=None).shift(1)
    return returns.rolling(_positive_window(window)).std()


def relative_volume(data: MarketData, *, window: int) -> pd.DataFrame:
    """前一日成交量除以截至该日的滚动平均成交量。"""
    volume = data.fields["volume"].shift(1)
    return volume.div(volume.rolling(_positive_window(window)).mean())


def return_volume_corr(data: MarketData, *, window: int) -> pd.DataFrame:
    """截至前一日的单日收益率和成交量变化率的滚动相关系数。"""
    returns = data.close.pct_change(fill_method=None).shift(1)
    volume_change = data.fields["volume"].pct_change(fill_method=None).shift(1)
    return returns.rolling(_positive_window(window)).corr(volume_change)


def kbar_mid(data: MarketData) -> pd.DataFrame:
    """前一日的收盘价与开盘价之差除以开盘价。"""
    open_price = data.fields["open"]
    return ((data.close - open_price) / open_price).shift(1)


def kbar_range(data: MarketData) -> pd.DataFrame:
    """前一日的最高价与最低价之差除以开盘价。"""
    fields = data.fields
    return ((fields["high"] - fields["low"]) / fields["open"]).shift(1)


def kbar_upper_shadow(data: MarketData) -> pd.DataFrame:
    """前一日的上影线长度除以开盘价。"""
    fields = data.fields
    body_top = np.maximum(fields["open"], data.close)
    return ((fields["high"] - body_top) / fields["open"]).shift(1)


def kbar_lower_shadow(data: MarketData) -> pd.DataFrame:
    """前一日的下影线长度除以开盘价。"""
    fields = data.fields
    body_bottom = np.minimum(fields["open"], data.close)
    return ((body_bottom - fields["low"]) / fields["open"]).shift(1)


def close_location(data: MarketData) -> pd.DataFrame:
    """前一日收盘价在当日最高、最低价区间的位置。"""
    high, low = data.fields["high"], data.fields["low"]
    return ((data.close - low) / (high - low + 1e-12)).shift(1)


def ohlc_channel_position(data: MarketData, *, window: int) -> pd.DataFrame:
    """前一日收盘价在滚动最高价、最低价区间的位置。"""
    n = _positive_window(window)
    ceiling = data.fields["high"].rolling(n).max()
    floor = data.fields["low"].rolling(n).min()
    return ((data.close - floor) / (ceiling - floor + 1e-12)).shift(1)

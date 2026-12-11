"""用 Python 因子函数快速完成截面打分、构仓和回测。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

import liudb
import numpy as np
import pandas as pd
from loguru import logger
from sources import get_prices

from minibacktest.base import Result
from minibacktest.engine import run_backtest
from minibacktest.evaluation.quantile import quantile_forward_returns
from minibacktest.figure_engine import plot_tearsheet
from minibacktest.market_data import MarketData, load_factor_fields
from minibacktest.portfolio.sizing import make_quantile_sizer
from minibacktest.rebalance import rebalance_dates
from minibacktest.signal.combine import combine_scores
from minibacktest.zscore.zscore import zscore_by_date

Factor = Callable[..., pd.DataFrame | pd.Series]


class Backtester:
    def __init__(
        self,
        tickers: list[str],
        start: str,
        end: str | None = None,
        *,
        freq: int = 21,
        n_quantiles: int = 5,
        initial_capital: float = 100_000.0,
        periods_per_year: float = 252,
        db_path: str = "data/sp500.db",
        commission_bps: float = 0.0,
        slippage_bps: float = 0.0,
        sizing_fn: Callable[[pd.Series, pd.DataFrame], pd.Series] | None = None,
    ) -> None:
        self.tickers = tickers  # 候选池
        self.start = start  # 行情窗口起始日期(拉取和回测读取共用)
        self.end = end  # 行情窗口结束日期, 不传则不限(拉取到最新, 读取到最新)
        self.freq = freq  # 调仓间隔(交易日数)
        self.n_quantiles = n_quantiles  # 分位数分组数(同时也是 plot() 里单调性检验图默认用的分组数)
        self.initial_capital = initial_capital
        self.periods_per_year = periods_per_year
        self.db_path = db_path
        self.commission_bps = commission_bps  # 单边佣金(bps), 按换手计, 默认 0
        self.slippage_bps = slippage_bps  # 单边滑点(bps), 计法同佣金, 默认 0

        # 仓位构造策略: (score, price) -> weight 的可插拔函数。不传就用
        # portfolio.sizing.make_quantile_sizer(n_quantiles) 包出来的默认
        # 行为(纯分位数多空), 跟以前完全一样。想用波动率中性化, 传
        # portfolio.sizing.make_vol_neutral_sizer(...) 的返回值进来即可,
        # Backtester 本身不需要为每种分组方式单独加开关参数。
        self.sizing_fn = sizing_fn or make_quantile_sizer(n_quantiles=n_quantiles)

        self.price: pd.DataFrame | None = None  # run() 之后: adj_close 宽表
        self.score: pd.Series | None = None  # run() 之后: 调仓日打分(多因子合成后)
        self.weight: pd.Series | None = None  # run() 之后: 调仓日目标权重
        self.result: Result | None = None  # run() 之后: base.Result
        self.quantile_returns: pd.Series | None = None  # plot() 之后: 分位数单调性检验数据

    def _pull_and_store(self) -> None:
        """拉价格数据存进 liudb(按主键覆盖, 重复跑不会产生重复数据)。"""
        logger.info(f"拉取 {len(self.tickers)} 只标的的价格数据, 区间 {self.start} ~ {self.end or '最新'}")
        prices = get_prices(self.tickers, start=self.start, end=self.end)
        liudb.init_schema(self.db_path)
        liudb.save_prices(prices, self.db_path)
        logger.info(f"存入 {len(prices)} 条价格记录到 {self.db_path}")

    def _load_price(self) -> pd.DataFrame:
        """从 liudb 按 tickers/start/end 查回复权后的 close 长表, 透视成宽表。

        走 liudb.Query/loader 的注册表查询路径: 过滤条件下推到 SQL 里,
        不会像 liudb.load_prices() 那样把整张 prices 表读出来; 取到的
        "close" 已经是复权后的价格(liudb 的 prices 注册表只登记复权口径)。
        """
        query = liudb.Query(
            columns=["close"], tickers=self.tickers, start=self.start, end=self.end
        )
        long = liudb.loader(request=query, path=self.db_path)
        wide = long["close"].unstack("ticker")
        return wide.sort_index()

    def run(
        self,
        factor: Factor,
        /,
        *,
        refresh_data: bool = False,
        **params: Any,
    ) -> Result:
        """调用 factor(data, **params) 并回测。默认使用本地 DuckDB 行情。"""
        return self.run_factors({"factor": partial(factor, **params)}, refresh_data=refresh_data)

    def run_factors(
        self,
        factors: Mapping[str, Factor],
        *,
        weights: dict[str, float] | None = None,
        refresh_data: bool = False,
    ) -> Result:
        """合成多个因子后回测。用 partial 绑定参数，weights 省略时等权。

        因子接收 MarketData，返回日期 × ticker 宽表，或索引为 (date, ticker)
        的 Series。因子自行保证在信号日只使用当时已知的数据。
        """
        if not factors:
            raise ValueError("请至少传入一个因子函数")
        if any(not callable(factor) for factor in factors.values()):
            raise TypeError("因子必须是可调用的 Python 函数")

        if refresh_data:
            self._pull_and_store()
        price = self._load_price()
        data = MarketData(
            price,
            partial(
                load_factor_fields,
                db_path=self.db_path,
                tickers=self.tickers,
                start=self.start,
                end=self.end,
                adjusted_close=price,
            ),
        )
        dates = rebalance_dates(price.index, self.freq)
        columns = {}
        for name, factor in factors.items():
            values = factor(data)
            if isinstance(values, pd.DataFrame):
                values = values.reindex(index=dates, columns=price.columns).stack()
                values.index = values.index.set_names(["date", "ticker"])
            elif (
                isinstance(values, pd.Series)
                and isinstance(values.index, pd.MultiIndex)
                and list(values.index.names) == ["date", "ticker"]
                and values.index.is_unique
            ):
                on_dates = values.index.get_level_values("date").isin(dates)
                in_universe = values.index.get_level_values("ticker").isin(price.columns)
                values = values[on_dates & in_universe]
            else:
                raise TypeError(f"因子 {name!r} 应返回日期 × ticker 宽表或带唯一 (date, ticker) 索引的 Series")
            columns[name] = values.replace([np.inf, -np.inf], np.nan)

        score = combine_scores(zscore_by_date(pd.DataFrame(columns)), weights=weights)
        weight = self.sizing_fn(score, price)
        result = run_backtest(
            price=price,
            target_weight=weight,
            freq=self.freq,
            initial_capital=self.initial_capital,
            periods_per_year=self.periods_per_year,
            commission_bps=self.commission_bps,
            slippage_bps=self.slippage_bps,
        )
        self.price, self.score, self.weight, self.result = price, score, weight, result
        self.quantile_returns = None
        return result

    def plot(self):
        """run() 跑完之后调用, 出一张 tearsheet 总览图(净值/回撤/滚动 Sharpe
        /月度热力图/分位数单调性检验)。

        Returns:
            matplotlib Figure。

        Raises:
            RuntimeError: 还没调用过 run()。
        """
        if self.result is None or self.score is None or self.price is None:
            raise RuntimeError("请先调用 run(), 拿到 result 之后才能画图")

        self.quantile_returns = quantile_forward_returns(
            self.score, self.price, freq=self.freq, n_quantiles=self.n_quantiles
        )
        return plot_tearsheet(
            self.result.equity_curve,
            quantile_returns=self.quantile_returns,
            periods_per_year=self.periods_per_year,
        )

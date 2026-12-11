# minibacktest

[![CI](https://github.com/20070316lbw-netizen/minibacktest/actions/workflows/ci.yml/badge.svg)](https://github.com/20070316lbw-netizen/minibacktest/actions/workflows/ci.yml)

个人用的日频截面因子回测框架。传入 Python 函数和这次实验的参数，就能跑截面标准化、分位数多空回测，查看净值、回撤、换手和各分位的前瞻收益。

## 跑一个因子

安装依赖：`uv sync`。

```python
from minibacktest.backtester import Backtester
from minibacktest.config import tickers
from minibacktest.factors import momentum
from minibacktest.report import print_result

bt = Backtester(
    tickers,
    start="2021-01-01",
    db_path="data/sp500.db",
    freq=21,
    n_quantiles=5,
    commission_bps=5,
    slippage_bps=5,
)

result = bt.run(momentum, window=126)
print_result(result)
bt.plot().savefig("momentum_126.png", dpi=120)

# 同一个回测对象可以直接换参数再跑
result = bt.run(momentum, window=63)
```

默认读取已有的 DuckDB 行情。初次准备数据或需要更新时传 `refresh_data=True`。费率按单边基点填写，1 bp 等于 0.01%。`bt.price`、`bt.score`、`bt.weight` 与 `bt.result` 可查看最近一次成功回测的数据和结果。

## 写自己的因子

函数可以直接放在实验脚本或 Notebook 里。第一个参数是 `MarketData`，其他参数随调用传入：

```python
def ma_gap(data, *, window):
    close = data.close.shift(1)
    return close / close.rolling(window).mean() - 1

result = bt.run(ma_gap, window=20)
```

`data.close` 是复权收盘价宽表。需要开、高、低或成交量时，访问 `data.fields["open"]`、`data.fields["high"]`、`data.fields["low"]` 或 `data.fields["volume"]`，行情会在本轮第一次访问时读取。因子可以返回日期 × ticker 的宽表，也可以返回以 `(date, ticker)` 为索引的 Series。

因子函数要自己控制信息可用时间。上例用 `shift(1)`，让信号日只读取前一日及更早行情，与内置因子口径一致。回测引擎在信号日后的下一交易日将新仓位计入收益。窗口所需历史从 `start` 开始读取，历史不足的因子值为空。内置标的名单是当前标普 500 成分股，用它回测历史区间会有幸存者偏差。详见 [因子与行情字段说明](docs/factors.md)。

## 合成多个因子

用 `partial` 绑定各因子的参数，字典键用作合成权重的名称。同一个函数也能同时跑多个窗口。

```python
from functools import partial

result = bt.run_factors(
    {
        "mom_126": partial(momentum, window=126),
        "ma_gap_20": partial(ma_gap, window=20),
    },
    weights={"mom_126": 0.7, "ma_gap_20": 0.3},
)
```

省略 `weights` 时，各因子截面标准化后等权合成。想自定义构仓，可在创建 `Backtester` 时传入 `sizing_fn`。已经有价格宽表和目标权重时，也可以直接调用 `minibacktest.engine.run_backtest`。

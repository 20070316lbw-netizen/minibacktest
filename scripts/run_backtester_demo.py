"""比较动量和短期反转组合在计费前后的回测结果。"""

from __future__ import annotations

from functools import partial
from pathlib import Path

from loguru import logger

from minibacktest.backtester import Backtester
from minibacktest.config import tickers
from minibacktest.factors import momentum, reversal
from minibacktest.report import print_result

factors = {
    "momentum": partial(momentum, window=126),
    "reversal": partial(reversal, window=5),
}
weights = {"momentum": 0.7, "reversal": 0.3}

common_kwargs = {
    "tickers": tickers,
    "start": "2010-01-01",
    "freq": 21,  # 月度调仓
    "n_quantiles": 5,
    "db_path": "data/sp500.db",
}

# 无费率(原来的行为) vs 有费率, 对比看手续费/滑点拖累有多大
bt = Backtester(**common_kwargs)
bt_cost = Backtester(**common_kwargs, commission_bps=5, slippage_bps=5)

result = bt.run_factors(factors, weights=weights)
logger.info("===== 不计手续费/滑点 =====")
print_result(result)
print(bt.score.groupby("date").size().tail())  # type: ignore # 顺手看一眼每个调仓日进了多少只票

result_cost = bt_cost.run_factors(factors, weights=weights)
logger.info("===== 单边佣金 5bp + 单边滑点 5bp =====")
print_result(result_cost)

logger.info(
    f"费用拖累: 年化换手率 {result_cost.turnover_ann_pct:.1f}%, "
    f"期末净值总拖累 {result_cost.total_cost_pct:.2f}%, "
    f"期末净值 {result.equity_final:,.0f} -> {result_cost.equity_final:,.0f}"
)

fig = bt_cost.plot()
out_dir = Path("outputs")
out_dir.mkdir(exist_ok=True)
out_path = out_dir / "backtester_demo_tearsheet_2010.png"
fig.savefig(out_path, dpi=120)
logger.info(f"图存到 {out_path.resolve()}")

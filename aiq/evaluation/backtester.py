"""TopK-Dropout backtester with raw-price trading and adjusted-share valuation."""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from unicodedata import east_asian_width

import numpy as np
import pandas as pd

from aiq.utils.decision import OrderDir
from aiq.utils.exchange import Exchange


@dataclass(frozen=True)
class Position:
    """单只股票的日终估值。持仓内权重按全部持仓市值计算，不含现金。"""

    instrument: str
    adjusted_shares: float
    adjusted_close: float
    market_value: float
    weight_in_holdings: float
    is_stale_price: bool


@dataclass(frozen=True)
class Portfolio:
    """单个交易日的完整日终记录。"""

    date: str
    portfolio_value: float
    daily_return: float
    buy_value: float
    sell_value: float
    turnover: float
    cash: float
    holdings_value: float
    holdings: Tuple[Position, ...]


@dataclass(frozen=True)
class _RebalancePlan:
    """信号日收盘后确定的次日卖出名单、买入优先级和单票预算。"""

    sell_list: Tuple[str, ...] = ()
    buy_list: Tuple[str, ...] = ()
    position_budget: float = 0.0


_BuyFill = Tuple[str, float, int, float, float]
_SellFill = Tuple[str, float, float, float]


class BaseBacktester(ABC):
    """Optionally restrict purchases using a daily boolean universe column."""

    def __init__(
        self,
        top_k: int,
        date_col: str = "Date",
        instrument_col: str = "Instrument",
        up_limit_col: str = "Up_limit",
        down_limit_col: str = "Down_limit",
        adj_factor_col: str = "Adj_factor",
        score_col: str = "PRED_RET_5D",
        universe_col: Optional[str] = None,
        trading_calendar: Optional[List[str]] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.top_k = top_k
        self.date_col = date_col
        self.instrument_col = instrument_col
        self.up_limit_col = up_limit_col
        self.down_limit_col = down_limit_col
        self.adj_factor_col = adj_factor_col
        self.score_col = score_col
        self.universe_col = universe_col
        self.trading_calendar = trading_calendar
        self.logger = logger or logging.getLogger(__name__)

    @abstractmethod
    def run(self, df: pd.DataFrame, **kwargs) -> Dict[str, float]:
        pass

    @staticmethod
    def _is_valid_price(value: Any) -> bool:
        """Accept only finite, strictly positive numeric prices or factors."""
        try:
            return bool(np.isfinite(value) and value > 0)
        except (TypeError, ValueError):
            return False

    def _log_header(self, title: str, width: int = 72) -> None:
        self.logger.info("═" * width)
        self.logger.info(f"  {title}")
        self.logger.info("═" * width)

    def _log_key_value(
        self, key: str, value: Any, indent: int = 2, width: int = 20
    ) -> None:
        self.logger.info(f"{' ' * indent}▸ {key:<{width}} {value}")

    @staticmethod
    def _display_width(text: str) -> int:
        """按终端显示列数计算宽度，中文和全角字符占两列。"""
        return sum(2 if east_asian_width(ch) in ("W", "F") else 1 for ch in text)

    def _log_table_header(
        self,
        *cols: Any,
        widths: Optional[List[int]] = None,
        aligns: Optional[List[str]] = None,
        indent: int = 4,
    ) -> Tuple[List[int], List[str]]:
        if widths is None:
            widths = [max(self._display_width(str(c)) + 4, 12) for c in cols]
        if aligns is None:
            aligns = ["<"] + [">"] * (len(cols) - 1)
        self._log_table_row(*cols, widths=widths, aligns=aligns, indent=indent)
        sep = " ".join("─" * w for w in widths)
        self.logger.info(f"{' ' * indent}{sep}")
        return widths, aligns

    def _log_table_row(
        self, *vals: Any, widths: List[int], aligns: List[str], indent: int = 4
    ) -> None:
        cells = []
        for value, align, width in zip(vals, aligns, widths):
            text = str(value)
            padding = max(0, width - self._display_width(text))
            cells.append(f"{text:{align}{len(text) + padding}}")
        self.logger.info(f"{' ' * indent}{' '.join(cells)}")

    def _log_daily_portfolio(self, portfolio: Portfolio) -> None:
        """输出日终交易摘要和持仓明细。"""
        self.logger.info(
            f"📅 {portfolio.date} | 总资产 {portfolio.portfolio_value:,.2f} | "
            f"日收益 {portfolio.daily_return:+.2%}"
        )
        self.logger.info(
            f"  买入成交额 {portfolio.buy_value:,.2f} | 卖出成交额 {portfolio.sell_value:,.2f} | "
            f"换手 {portfolio.turnover:.2%}"
        )
        self.logger.info(
            f"  持仓 {len(portfolio.holdings)} 只 | "
            f"持仓市值 {portfolio.holdings_value:,.2f} | 可用现金 {portfolio.cash:,.2f}"
        )
        if not portfolio.holdings:
            return

        widths, aligns = self._log_table_header(
            "股票代码",
            "复权份额",
            "后复权收盘价",
            "持仓市值",
            "持仓内权重",
            widths=[12, 14, 14, 14, 10],
            indent=2,
        )
        for holding in portfolio.holdings:
            self._log_table_row(
                holding.instrument,
                f"{holding.adjusted_shares:,.6f}",
                f"{holding.adjusted_close:.2f}",
                f"{holding.market_value:,.2f}",
                f"{holding.weight_in_holdings:.2%}",
                widths=widths,
                aligns=aligns,
                indent=2,
            )


class TopKDropoutBacktester(BaseBacktester):
    def _log_trade_fills(
        self,
        plan: _RebalancePlan,
        buy_fills: List[_BuyFill],
        sell_fills: List[_SellFill],
    ) -> None:
        """输出买卖成交明细和未完成的调仓计划。"""
        if sell_fills:
            self.logger.info(f"  ▶ 卖出 {len(sell_fills)} 只")
            widths, aligns = self._log_table_header(
                "代码",
                "卖出成交额",
                "费用合计",
                "净回笼金额",
                widths=[14, 14, 12, 14],
                indent=4,
            )
            for instrument, trade_value, transaction_cost, net_proceeds in sell_fills:
                self._log_table_row(
                    instrument,
                    f"{trade_value:,.2f}",
                    f"{transaction_cost:,.2f}",
                    f"{net_proceeds:,.2f}",
                    widths=widths,
                    aligns=aligns,
                    indent=4,
                )

        if buy_fills:
            self.logger.info(f"  ▶ 买入 {len(buy_fills)} 只")
            widths, aligns = self._log_table_header(
                "代码",
                "成交价",
                "买入股数",
                "佣金",
                "买入成交额",
                widths=[14, 10, 12, 10, 14],
                indent=4,
            )
            for instrument, price, shares, trade_value, commission in buy_fills:
                self._log_table_row(
                    instrument,
                    f"{price:.2f}",
                    f"{shares}",
                    f"{commission:,.2f}",
                    f"{trade_value:,.2f}",
                    widths=widths,
                    aligns=aligns,
                    indent=4,
                )

        unexecuted_sells = len(plan.sell_list) - len(sell_fills)
        unexecuted_buys = len(plan.buy_list) - len(buy_fills)
        if unexecuted_sells or unexecuted_buys:
            self.logger.info(
                f"  调仓未完成  卖出 {unexecuted_sells} 只，买入 {unexecuted_buys} 只"
            )

    def run(
        self,
        df: pd.DataFrame,
        initial_capital: float = 1_000_000,
        trading_days_per_year: int = 252,
        n_drop: int = 5,
        hold_thresh: int = 1,
        commission_rate: float = 0.0003,
        stamp_duty_rate: float = 0.001,
        min_commission: float = 5,
        risk_degree: float = 0.95,
        forbid_all_trade_at_limit: bool = False,
    ) -> Dict[str, float]:
        cash = initial_capital
        # positions stores synthetic adjusted shares: raw shares / entry adj_factor.
        # Raw prices still drive lot sizing, order values and exchange limit checks.
        positions: Dict[str, float] = {}
        entry_day_indices: Dict[str, int] = {}
        last_adjusted_prices: Dict[str, float] = {}

        # 初始资金作为基准净值，每个回测交易日记录一次收益。
        nav_series: List[float] = [initial_capital]
        turnover_series: List[float] = []
        exchange = Exchange()

        def _calculate_buy_quantity(
            price: float, budget: float, available_cash: float
        ) -> int:
            """按单票市值预算和含佣金的可用现金计算整手股数。"""
            buy_budget = min(
                budget,
                available_cash / (1.0 + commission_rate),
                available_cash - min_commission,
            )
            # 修正整手临界点的浮点舍入，再按实际金额复核预算。
            lots = np.nextafter(buy_budget / (price * 100), np.inf)
            shares = max(0, int(lots)) * 100
            trade_value = shares * price
            if (
                trade_value > budget
                or trade_value + max(trade_value * commission_rate, min_commission)
                > available_cash
            ):
                shares = max(0, shares - 100)
            return shares

        self._log_header("【TopK-Dropout 策略启动】", width=72)
        self._log_key_value("初始资金", f"{initial_capital:>15,.2f}", width=18)
        self._log_key_value("持仓上限", f"{self.top_k:>15} 只", width=18)
        self._log_key_value("每期最多调出", f"{n_drop:>15} 只", width=18)
        self._log_key_value("最短持有期", f"{hold_thresh:>15} 日", width=18)
        self._log_key_value("目标股票仓位", f"{risk_degree:>15.2%}", width=18)
        self._log_key_value("佣金费率", f"{commission_rate:>15.4%}", width=18)
        self._log_key_value("印花税率", f"{stamp_duty_rate:>15.4%}", width=18)
        limit_mode = (
            "禁止双向交易" if forbid_all_trade_at_limit else "允许卖涨停/买跌停"
        )
        self._log_key_value("全天封板限制", limit_mode, width=18)
        self.logger.info("═" * 72)

        if self.trading_calendar is None:
            raise ValueError("必须提供完整的市场交易日历 trading_calendar")
        if df.empty:
            return {}

        df = df.copy()
        if not {"High", "Low"}.issubset(df.columns):
            raise ValueError("全天 VWAP 回测需要 High 和 Low 判断涨跌停")
        if self.adj_factor_col not in df.columns:
            raise ValueError(f"缺少复权因子列: {self.adj_factor_col}")
        df[self.adj_factor_col] = pd.to_numeric(
            df[self.adj_factor_col], errors="coerce"
        )
        raw_close = pd.to_numeric(df["Close"], errors="coerce")
        valid_close = raw_close.gt(0) & df[self.adj_factor_col].gt(0)
        df["_AdjClose"] = (raw_close * df[self.adj_factor_col]).where(valid_close)

        if self.universe_col is not None:
            if self.universe_col not in df.columns:
                raise ValueError(f"缺少每日股票池标记列: {self.universe_col}")
            if not pd.api.types.is_bool_dtype(df[self.universe_col]):
                raise ValueError(f"每日股票池标记列必须为布尔类型: {self.universe_col}")
            df[self.universe_col] = df[self.universe_col].fillna(False)
            df.loc[~df[self.universe_col], self.score_col] = np.nan

        # Exclude invalid signals and recheck trading restrictions on execution.
        if "Is_st" in df:
            df["Is_st"] = df["Is_st"].ne(0).fillna(True)
            df.loc[df["Is_st"], self.score_col] = np.nan
        if "Is_suspend" in df:
            df.loc[df["Is_suspend"].ne(0).fillna(True), self.score_col] = np.nan
        df[self.date_col] = pd.to_datetime(df[self.date_col]).dt.strftime("%Y-%m-%d")
        full_calendar = sorted(
            set(pd.to_datetime(self.trading_calendar).strftime("%Y-%m-%d"))
        )

        # 日历可包含预加载历史，但只模拟输入数据覆盖的日期区间。
        start_date = df[self.date_col].min()
        end_date = df[self.date_col].max()
        calendar = [d for d in full_calendar if start_date <= d <= end_date]

        def _record_daily_portfolio(
            date: str,
            daily_quotes: Dict[str, Dict[str, Any]],
            buy_value: float,
            sell_value: float,
            is_opening_portfolio: bool = False,
        ) -> Portfolio:
            """计算日终持仓市值、组合收益率和换手率。"""
            holdings_value = 0.0
            valued_holdings = []
            for instrument, adjusted_shares in positions.items():
                adjusted_close = daily_quotes.get(instrument, {}).get("_AdjClose")
                is_stale_price = not self._is_valid_price(adjusted_close)
                if is_stale_price:
                    adjusted_close = last_adjusted_prices.get(instrument)
                    if not self._is_valid_price(adjusted_close):
                        raise ValueError(
                            f"{date}: 持仓 {instrument} 缺少有效后复权收盘价及历史估值价格"
                        )
                else:
                    adjusted_close = float(adjusted_close)
                    last_adjusted_prices[instrument] = adjusted_close

                market_value = adjusted_shares * adjusted_close
                holdings_value += market_value
                valued_holdings.append(
                    (
                        instrument,
                        adjusted_shares,
                        adjusted_close,
                        market_value,
                        is_stale_price,
                    )
                )

            valued_holdings.sort(key=lambda holding: holding[3], reverse=True)
            holdings = tuple(
                Position(
                    instrument=instrument,
                    adjusted_shares=adjusted_shares,
                    adjusted_close=adjusted_close,
                    market_value=market_value,
                    weight_in_holdings=(
                        market_value / holdings_value if holdings_value > 0 else 0.0
                    ),
                    is_stale_price=is_stale_price,
                )
                for instrument, adjusted_shares, adjusted_close, market_value, is_stale_price in valued_holdings
            )

            portfolio_value = cash + holdings_value
            daily_return = portfolio_value / nav_series[-1] - 1.0
            nav_series.append(portfolio_value)

            # 建仓日按买入金额计换手；其余日期沿用买卖金额均值口径。
            turnover_value = (
                buy_value if is_opening_portfolio else (buy_value + sell_value) / 2
            )
            turnover = turnover_value / portfolio_value if portfolio_value > 0 else 0.0
            turnover_series.append(turnover)

            return Portfolio(
                date=date,
                portfolio_value=portfolio_value,
                daily_return=daily_return,
                buy_value=buy_value,
                sell_value=sell_value,
                turnover=turnover,
                cash=cash,
                holdings_value=holdings_value,
                holdings=holdings,
            )

        def _build_rebalance_plan(
            portfolio: Portfolio,
            daily_quotes: Dict[str, Dict[str, Any]],
            execution_index: int,
        ) -> _RebalancePlan:
            """按信号日收盘价和日终净值制定下一交易日的换仓计划。"""
            position_budget = portfolio.portfolio_value * risk_degree / self.top_k
            scores = {
                instrument: row[self.score_col]
                for instrument, row in daily_quotes.items()
                if np.isfinite(row[self.score_col])
            }

            def score(instrument: str) -> float:
                return scores.get(instrument, float("-inf"))

            buy_candidates = sorted(
                (
                    instrument
                    for instrument in scores
                    if instrument not in positions
                    and self._is_valid_price(daily_quotes[instrument]["Close"])
                    and daily_quotes[instrument]["Close"] * 100 <= position_budget
                ),
                key=score,
                reverse=True,
            )

            # 空缺仓位优先补足，其余候选与原持仓合并排序，同分优先保留持仓。
            available_slots = self.top_k - len(positions)
            rebalance_candidates = buy_candidates[: max(0, available_slots + n_drop)]
            ranked_universe = sorted(
                [*positions, *rebalance_candidates], key=score, reverse=True
            )
            sell_list = tuple(
                instrument
                for instrument in ranked_universe[self.top_k :]
                if instrument in positions
                and execution_index - entry_day_indices[instrument] >= hold_thresh
            )
            buy_list = tuple(rebalance_candidates[: available_slots + len(sell_list)])
            return _RebalancePlan(sell_list, buy_list, position_budget)

        def _execute_rebalance_plan(
            day_index: int,
            daily_quotes: Dict[str, Dict[str, Any]],
            plan: _RebalancePlan,
        ) -> Tuple[float, float, List[_BuyFill], List[_SellFill]]:
            """按当日 VWAP 执行上一交易日的计划，未成交订单当日失效。"""
            nonlocal cash

            def _is_tradable(row: Dict[str, Any], direction: OrderDir) -> bool:
                if not self._is_valid_price(row.get(self.adj_factor_col)):
                    return False
                if direction == OrderDir.BUY:
                    if self.universe_col is not None and not row[self.universe_col]:
                        return False
                    if row.get("Is_st", False):
                        return False
                return exchange.is_stock_tradable(
                    row=row,
                    price_col="VWAP",
                    up_limit_col=self.up_limit_col,
                    down_limit_col=self.down_limit_col,
                    direction=None if forbid_all_trade_at_limit else direction,
                )

            daily_sell_value = 0.0
            sell_fills = []
            for instrument in plan.sell_list:
                row = daily_quotes.get(instrument)
                if row is None or not _is_tradable(row, OrderDir.SELL):
                    continue
                trade_value = (
                    positions.pop(instrument) * row["VWAP"] * row[self.adj_factor_col]
                )
                commission = max(trade_value * commission_rate, min_commission)
                stamp_duty = trade_value * stamp_duty_rate
                transaction_cost = commission + stamp_duty
                net_proceeds = trade_value - transaction_cost
                daily_sell_value += trade_value
                cash += net_proceeds
                entry_day_indices.pop(instrument)
                sell_fills.append(
                    (instrument, trade_value, transaction_cost, net_proceeds)
                )

            # 只使用实际卖出后释放的仓位和现金，按原定优先级执行买单。
            daily_buy_value = 0.0
            buy_fills = []
            available_slots = self.top_k - len(positions)
            for instrument in plan.buy_list[:available_slots]:
                row = daily_quotes.get(instrument)
                if row is None or not _is_tradable(row, OrderDir.BUY):
                    continue
                price = row["VWAP"]
                shares = _calculate_buy_quantity(price, plan.position_budget, cash)
                if shares < 100:
                    continue
                trade_value = shares * price
                commission = max(trade_value * commission_rate, min_commission)
                daily_buy_value += trade_value
                cash -= trade_value + commission
                positions[instrument] = shares / row[self.adj_factor_col]
                entry_day_indices[instrument] = day_index
                buy_fills.append((instrument, price, shares, trade_value, commission))

            return daily_buy_value, daily_sell_value, buy_fills, sell_fills

        daily_groups = df.groupby(self.date_col, sort=False)
        plan = _RebalancePlan()
        for day_index, date in enumerate(calendar):
            if date not in daily_groups.indices:
                raise ValueError(f"{date}: 回测区间内缺少整日行情，请补齐数据")
            daily = daily_groups.get_group(date)
            daily_quotes = daily.set_index(self.instrument_col).to_dict(orient="index")

            is_opening_portfolio = not positions
            buy_value, sell_value, buy_fills, sell_fills = _execute_rebalance_plan(
                day_index, daily_quotes, plan
            )
            self._log_trade_fills(plan, buy_fills, sell_fills)
            portfolio = _record_daily_portfolio(
                date,
                daily_quotes,
                buy_value,
                sell_value,
                is_opening_portfolio=is_opening_portfolio,
            )
            self._log_daily_portfolio(portfolio)
            plan = _build_rebalance_plan(
                portfolio, daily_quotes, execution_index=day_index + 1
            )

        nav = np.asarray(nav_series)
        daily_returns = nav[1:] / nav[:-1] - 1.0
        if len(daily_returns) == 0:
            return {}
        growth_factor = nav[-1] / initial_capital
        cumulative_return = growth_factor - 1.0
        annualized_return = (
            growth_factor ** (trading_days_per_year / len(daily_returns)) - 1.0
        )
        daily_volatility = daily_returns.std()
        sharpe_ratio = (
            daily_returns.mean() / daily_volatility * np.sqrt(trading_days_per_year)
            if daily_volatility > 0
            else 0.0
        )
        max_drawdown = np.min(nav / np.maximum.accumulate(nav) - 1.0)
        annualized_volatility = daily_volatility * np.sqrt(trading_days_per_year)
        average_turnover = np.mean(turnover_series)

        self._log_header("【TopK-Dropout 策略结束】", width=72)
        self._log_key_value("最终总资产", f"{nav[-1]:>15,.2f}", width=16)
        self._log_key_value("累计收益率", f"{cumulative_return:>+15.4%}", width=16)
        self._log_key_value("年化收益率", f"{annualized_return:>+15.4%}", width=16)
        self._log_key_value("夏普比率", f"{sharpe_ratio:>15.4f}", width=16)
        self._log_key_value("最大回撤", f"{max_drawdown:>+15.4%}", width=16)
        self._log_key_value("年化波动率", f"{annualized_volatility:>15.4%}", width=16)
        self._log_key_value("平均单边换手率", f"{average_turnover:>15.4%}", width=16)
        self.logger.info("═" * 72)
        return {
            "CumRet": cumulative_return,
            "AnnRet": annualized_return,
            "Sharpe": sharpe_ratio,
            "MaxDrawdown": max_drawdown,
            "AnnVol": annualized_volatility,
            "AvgTurnover": average_turnover,
        }

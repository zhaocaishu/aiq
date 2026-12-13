from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .decision import OrderDir


class Exchange:
    """Simplified exchange simulator for trading restrictions (suspension & limit-up/down)."""

    def check_stock_limit(
        self,
        row: Dict[str, Any],
        price_col: str,
        up_limit_col: str,
        down_limit_col: str,
        direction: Optional[OrderDir] = None,
    ) -> bool:
        """
        返回 True 表示禁止交易，False 表示未触发限制。

        direction:
            None: 涨停、跌停均禁止交易。
            OrderDir.BUY: 禁止买入涨停股票。
            OrderDir.SELL: 禁止卖出跌停股票。

        全天 VWAP 成交按日内最低价和最高价判断是否全天封板。
        价格字段应为数值类型；无效或缺失价格数据禁止交易。
        +inf/-inf 可分别表示没有涨停价/跌停价限制。
        """
        if direction not in (None, OrderDir.BUY, OrderDir.SELL):
            raise ValueError(f"direction {direction} is not supported")

        price = row.get(price_col)
        if pd.isna(price) or not np.isfinite(price) or price <= 0:
            return True

        low = high = price
        if price_col == "VWAP":
            low, high = row.get("Low"), row.get("High")
            if pd.isna(low) or pd.isna(high) or not 0 < low <= high < np.inf:
                return True

        up_limit = row.get(up_limit_col)
        down_limit = row.get(down_limit_col)

        if pd.isna(up_limit) or pd.isna(down_limit):
            return True

        valid_up = (np.isfinite(up_limit) and up_limit > 0) or up_limit == np.inf
        valid_down = (
            np.isfinite(down_limit) and down_limit > 0
        ) or down_limit == -np.inf

        if not valid_up or not valid_down or down_limit > up_limit:
            return True

        if direction == OrderDir.BUY:
            return bool(low >= up_limit)

        if direction == OrderDir.SELL:
            return bool(high <= down_limit)

        return bool(low >= up_limit or high <= down_limit)

    def check_stock_suspended(self, row: Dict[str, Any]) -> bool:
        """Conservatively treat missing or invalid quotes as suspended."""
        suspended = row.get("Is_suspend", 0)
        if pd.isna(suspended) or suspended != 0:
            return True

        close = row.get("Close")
        if pd.isna(close) or not np.isfinite(close) or close <= 0:
            return True

        return False

    def is_stock_tradable(
        self,
        row: Dict[str, Any],
        price_col: str,
        up_limit_col: str,
        down_limit_col: str,
        direction: Optional[OrderDir] = None,
    ) -> bool:
        """Return True if stock is tradable (not suspended and not hitting limit)."""
        if self.check_stock_suspended(row):
            return False

        return not self.check_stock_limit(
            row, price_col, up_limit_col, down_limit_col, direction
        )

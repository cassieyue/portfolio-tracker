from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Literal

Kind = Literal["BUY", "SELL", "DEPOSIT", "WITHDRAW"]


@dataclass(frozen=True)
class Entry:
    date: datetime.date
    kind: Kind
    ticker: str | None = None      # None for DEPOSIT/WITHDRAW
    shares: float | None = None    # > 0 for BUY/SELL
    price: float | None = None     # local currency, > 0 for BUY/SELL
    amount: float | None = None    # USD, > 0 for DEPOSIT/WITHDRAW
    note: str = ""
    reason: str = ""
    thesis: str = ""
    id: int | None = None

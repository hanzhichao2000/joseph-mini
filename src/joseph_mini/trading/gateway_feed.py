from collections import deque
from collections.abc import Callable
from datetime import datetime

from joseph_mini.trading.models import Bar


class GatewayFeed:
    def __init__(self) -> None:
        self._bars: deque[Bar] = deque()
        self._closed = False
        self._liquidation_bar_visible: Callable[[str, datetime], bool] | None = None
        self.pushed = 0

    def push(self, bar: Bar) -> None:
        if self._closed:
            raise ValueError("feed is closed")
        self._bars.append(bar)
        self.pushed += 1

    def fetch(self) -> Bar | None:
        return self._bars.popleft() if self._bars else None

    @property
    def ended(self) -> bool:
        return self._closed and not self._bars

    def close(self) -> None:
        self._closed = True

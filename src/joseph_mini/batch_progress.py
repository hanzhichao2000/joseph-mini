"""Safe, optional batch progress: only fixed labels and numeric counts cross the boundary."""

from collections.abc import Callable, Iterable

Progress = Callable[[str, int, int], None]


def report(callback: Progress | None, phase: str, completed: int = 0, total: int = 0) -> None:
    if callback is not None:
        callback(phase, completed, total)


def progress_text(phase: str, completed: int, total: int) -> str:
    label = f"Batch · {phase}"
    if total <= 0 or not 0 <= completed <= total:
        return label
    steps = 20 * completed // total
    return f"{label}  {'━' * steps}{'─' * (20 - steps)}  {completed}/{total}  {completed * 100 // total}%"


class ReplayProgress:
    """Count completed strategy sessions without resetting between accounts."""

    def __init__(self, callback: Progress | None, lengths: Iterable[int]) -> None:
        self.callback = callback
        sizes = tuple(lengths)
        self.total = sum(sizes) if all(sizes) else 0
        self.done = 0
        report(callback, "replay", 0, self.total)

    def advance(self) -> None:
        self.done += 1
        if self.done in (1, self.total) or self.done % max(1, self.total // 100) == 0:
            report(self.callback, "replay", self.done, self.total)

"""RunContext: per-run state passed to every step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from .config import Input, Params
from .manifest import Manifest


# progress(stage, done, total): called by long-running steps as they work
# through molecules. Lets the UI draw a per-molecule progress bar + ETA.
ProgressFn = Callable[[str, int, int], None]

# Steps report every TICK_EVERY rows (plus once at the end) so the callback
# overhead stays negligible on large DBs.
TICK_EVERY = 50


@dataclass
class RunContext:
    run_id: str
    params: Params
    manifest: Manifest
    input: Input   # the source DB currently being processed
    progress: Optional[ProgressFn] = None

    def tick(self, stage: str, done: int, total: int) -> None:
        """Report progress for `stage`. No-op when no callback is attached;
        throttled to every TICK_EVERY rows, always reports the final row."""
        if self.progress is not None and (done % TICK_EVERY == 0 or done >= total):
            self.progress(stage, done, total)

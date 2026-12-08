from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

log = logging.getLogger(__name__)


@dataclass
class LoadingProfiler:
    """Opt-in structured diagnostics for lazy loading."""

    enabled: bool = False
    max_batches: int = 1
    events: list[dict] = field(default_factory=list)
    cache_hit: bool | None = None

    def record_cache(self, cache_hit: bool | None) -> None:
        self.cache_hit = cache_hit
        if self.enabled:
            log.info("lazy split cache hit=%s", cache_hit)

    def record_fetch(
        self,
        split: str,
        batch_index: int,
        n_rows: int,
        n_genes: int,
        fetch_seconds: float,
    ) -> None:
        if not self.enabled or len(self.events) >= self.max_batches:
            return

        event = {
            "event_type": "fetch",
            "split": split,
            "batch_index": int(batch_index),
            "n_rows": int(n_rows),
            "n_genes": int(n_genes),
            "fetch_seconds": float(fetch_seconds),
            "pid": os.getpid(),
        }
        self.events.append(event)
        log.info("lazy loading fetch profile: %s", event)

    def record_batch(
        self,
        split: str,
        batch_index: int,
        n_rows: int,
        n_genes: int,
        fetch_seconds: float,
        densify_seconds: float,
        controls: bool,
    ) -> None:
        if not self.enabled or len(self.events) >= self.max_batches:
            return

        multiplier = 2 if controls else 1
        dense_mb = n_rows * n_genes * 4 * multiplier / 1_000_000
        event = {
            "split": split,
            "batch_index": int(batch_index),
            "n_rows": int(n_rows),
            "n_genes": int(n_genes),
            "fetch_seconds": float(fetch_seconds),
            "densify_seconds": float(densify_seconds),
            "dense_mb_estimate": dense_mb,
            "controls": bool(controls),
            "pid": os.getpid(),
        }
        self.events.append(event)
        log.info("lazy loading batch profile: %s", event)

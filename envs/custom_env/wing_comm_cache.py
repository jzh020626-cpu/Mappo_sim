"""Receiver-side cache and timestamp-derived freshness model.

AoI is never sampled directly. Messages carry a source timestamp, may be delayed
or dropped, and the receiver cache computes AoI as now - latest_source_stamp.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ReceiverCache:
    """Latest receiver-side value with source and receive timestamps."""

    latest_value: Any = None
    source_stamp: float = 0.0
    recv_time: float = 0.0
    valid: bool = False

    def update(self, value: Any, source_stamp: float, recv_time: float) -> None:
        self.latest_value = np.array(value, dtype=np.float64, copy=True)
        self.source_stamp = float(source_stamp)
        self.recv_time = float(recv_time)
        self.valid = True

    def aoi(self, now: float) -> float:
        if not self.valid:
            return float('inf')
        return max(0.0, float(now) - self.source_stamp)

    def stale(self, now: float, threshold_s: float) -> bool:
        return self.aoi(now) > float(threshold_s)


@dataclass
class DelayDropModel:
    """Network delay/drop process used before receiver-cache update."""

    mean_s: float
    std_s: float
    max_s: float
    drop_prob: float
    rng: np.random.Generator

    def sample_delay(self) -> float:
        delay = self.rng.normal(self.mean_s, self.std_s)
        return float(np.clip(delay, 0.0, self.max_s))

    def dropped(self) -> bool:
        return bool(self.rng.random() < self.drop_prob)


@dataclass
class ScheduledMessageChannel:
    """Sensor/scheduler/network/cache abstraction for freshness experiments."""

    sensor_period_s: float
    scheduler_tick_s: float
    t_min_s: float
    t_max_s: float
    age_threshold_s: float
    delay_model: DelayDropModel
    send_newest: bool = True
    cache: ReceiverCache = field(default_factory=ReceiverCache)

    def __post_init__(self) -> None:
        self.pending: list[tuple[float, float, np.ndarray]] = []
        self.next_sensor_time = 0.0
        self.next_scheduler_time = 0.0
        self.generated_value: np.ndarray | None = None
        self.generated_source_stamp = -float('inf')
        self.last_sent_source_stamp = -float('inf')
        self.last_tx_time = -float('inf')
        self.tx_count = 0
        self.drop_count = 0

    def reset(self, initial_value: Any, t0: float = 0.0, valid: bool = True) -> None:
        self.pending.clear()
        self.next_sensor_time = float(t0)
        self.next_scheduler_time = float(t0)
        self.generated_value = np.array(initial_value, dtype=np.float64, copy=True)
        self.generated_source_stamp = float(t0)
        self.last_sent_source_stamp = -float('inf')
        self.last_tx_time = -float('inf')
        self.tx_count = 0
        self.drop_count = 0
        self.cache = ReceiverCache()
        if valid:
            self.cache.update(initial_value, float(t0), float(t0))

    def submit(self, source_time: float, value: Any) -> None:
        self.generated_value = np.array(value, dtype=np.float64, copy=True)
        self.generated_source_stamp = float(source_time)

    def update(self, now: float, true_value: Any | None = None, force_source: bool = False) -> ReceiverCache:
        now = float(now)
        eps = 1e-12
        if force_source and true_value is not None:
            self.submit(now, true_value)
        else:
            while self.next_sensor_time <= now + eps:
                if true_value is not None:
                    self.submit(self.next_sensor_time, true_value)
                self.next_sensor_time += self.sensor_period_s

        while self.next_scheduler_time <= now + eps:
            self._scheduler_tick(self.next_scheduler_time)
            self.next_scheduler_time += self.scheduler_tick_s

        self._deliver(now)
        return self.cache

    def _scheduler_tick(self, tx_time: float) -> None:
        if self.generated_value is None:
            return
        if self.generated_source_stamp <= self.last_sent_source_stamp + 1e-12:
            return
        if tx_time - self.last_tx_time < self.t_min_s - 1e-12:
            return
        generated_age = max(0.0, tx_time - self.generated_source_stamp)
        since_tx = float('inf') if not np.isfinite(self.last_tx_time) else tx_time - self.last_tx_time
        should_send = self.send_newest or generated_age >= self.age_threshold_s or since_tx >= self.t_max_s
        if not should_send:
            return
        self.tx_count += 1
        self.last_tx_time = float(tx_time)
        self.last_sent_source_stamp = float(self.generated_source_stamp)
        if self.delay_model.dropped():
            self.drop_count += 1
            return
        arrival = float(tx_time) + self.delay_model.sample_delay()
        self.pending.append((arrival, self.generated_source_stamp, self.generated_value.copy()))
        self.pending.sort(key=lambda item: item[0])

    def _deliver(self, now: float) -> None:
        ready = [item for item in self.pending if item[0] <= now + 1e-12]
        self.pending = [item for item in self.pending if item[0] > now + 1e-12]
        for arrival, source_stamp, value in ready:
            if (not self.cache.valid) or source_stamp >= self.cache.source_stamp:
                self.cache.update(value, source_stamp, arrival)


def watchdog_mode(cmd_aoi_s: float, age_safe_s: float, age_stop_s: float) -> tuple[str, float]:
    """Return watchdog mode and multiplicative command scale."""
    if not np.isfinite(cmd_aoi_s) or cmd_aoi_s >= age_stop_s:
        return 'stop', 0.0
    if cmd_aoi_s <= age_safe_s:
        return 'normal', 1.0
    span = max(1e-9, age_stop_s - age_safe_s)
    scale = max(0.0, 1.0 - (cmd_aoi_s - age_safe_s) / span)
    return 'decay', float(scale)

"""Alert policy: turns a stream of fall probabilities into alert states and events.

The same implementation runs in evaluation (offline, over recorded clips) and in the API
(online, per session), so reported metrics describe exactly what the product does.

Per update ``(t_s, p)``:

1. ``smoothed`` = exponential moving average of ``p`` (``ema_alpha``).
2. An event **starts** when at least ``k`` of the last ``n`` smoothed scores are at or above
   ``enter_threshold`` and the cooldown since the previous start has passed.
3. An active event **ends** when ``smoothed`` drops below ``exit_threshold`` (hysteresis).
4. State is ``fall`` during an event, ``watch`` when ``smoothed >= exit_threshold``
   without an event (or while an event awaits confirmation), otherwise ``normal``.

**Confirmation** (``confirm_s > 0``): when the start condition is met the event is first
*pending*. It is raised ``confirm_s`` later unless an update in between reports that the
person walked out of the picture (``left_view``, see
:func:`safe_guard_core.features.left_view`); then it is dropped, and a new event needs
``k`` fresh high scores. No event starts while the person is out of the picture. After a
real fall the person is still on the floor in view; someone walking out under the camera
is not. The event's ``start_s`` is the time it is raised. If the stream ends while an event is
pending, :meth:`AlertPolicy.finish` raises it at the last update (nothing showed the
person leaving).

**Uncertainty** (``max_spread``, ensembles only): a window counts towards the start
condition only if the ensemble members agree, i.e. the spread of their probabilities is at
most ``max_spread`` (v2 used MC dropout for the same purpose). Off when ``None``.

A gap longer than ``reset_gap_s`` between updates (stream interrupted) resets the
smoothing and history, and ends an active event. Updates with a timestamp not after the
previous one are ignored.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

State = Literal["normal", "watch", "fall"]


class PolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ema_alpha: float = Field(default=0.5, gt=0, le=1)
    enter_threshold: float = Field(default=0.6, ge=0, le=1)
    exit_threshold: float = Field(default=0.4, ge=0, le=1)
    k: int = Field(default=2, ge=1)
    n: int = Field(default=3, ge=1)
    cooldown_s: float = Field(default=30.0, ge=0)
    reset_gap_s: float = Field(default=2.0, gt=0)
    confirm_s: float = Field(default=0.0, ge=0)
    max_spread: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _consistent(self) -> PolicyConfig:
        if self.exit_threshold > self.enter_threshold:
            raise ValueError("exit_threshold must not exceed enter_threshold")
        if self.k > self.n:
            raise ValueError("k must not exceed n")
        return self


@dataclass(frozen=True)
class PolicyOutput:
    t_s: float
    p: float
    smoothed: float
    state: State
    event_started: bool = False
    event_ended: bool = False
    spread: float = 0.0


@dataclass(frozen=True)
class AlertEvent:
    start_s: float
    end_s: float  # equals the last update time if the stream ended during the event
    peak: float


class AlertPolicy:
    def __init__(self, config: PolicyConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self._ema: float | None = None
        self._last_t: float | None = None
        self._recent: deque[bool] = deque(maxlen=self.config.n)
        self._in_event = False
        self._pending: float | None = None  # trigger time of an event awaiting confirmation
        self._event_start = 0.0
        self._event_peak = 0.0
        self._last_start: float | None = None
        self._last_out: PolicyOutput | None = None
        self.events: list[AlertEvent] = []

    @property
    def in_event(self) -> bool:
        return self._in_event

    def _open_event(self, t_s: float) -> None:
        self._in_event = True
        self._pending = None
        self._event_start = t_s
        self._last_start = t_s

    def _close_event(self, t_s: float) -> None:
        self.events.append(AlertEvent(self._event_start, t_s, self._event_peak))
        self._in_event = False

    def update(
        self, t_s: float, p: float, left_view: bool = False, spread: float = 0.0
    ) -> PolicyOutput:
        cfg = self.config
        if self._last_t is not None and t_s <= self._last_t and self._last_out is not None:
            return self._last_out
        if not math.isfinite(p):
            p = 0.0
        p = min(1.0, max(0.0, p))

        ended = False
        if self._last_t is not None and t_s - self._last_t > cfg.reset_gap_s:
            if self._in_event:
                self._close_event(self._last_t)
                ended = True
            self._pending = None  # cannot confirm across an interrupted stream
            self._ema = None
            self._recent.clear()

        self._ema = p if self._ema is None else cfg.ema_alpha * p + (1 - cfg.ema_alpha) * self._ema
        s = self._ema
        agreed = cfg.max_spread is None or not spread > cfg.max_spread
        self._recent.append(s >= cfg.enter_threshold and agreed)
        self._last_t = t_s

        started = False
        if self._in_event:
            self._event_peak = max(self._event_peak, s)
            if s < cfg.exit_threshold:
                self._close_event(t_s)
                ended = True
        elif self._pending is not None:
            self._event_peak = max(self._event_peak, s)
            if left_view:
                self._pending = None
                self._recent.clear()  # a new event needs fresh evidence
            elif t_s - self._pending >= cfg.confirm_s - 1e-9:
                self._open_event(t_s)
                started = True
        else:
            cooled = self._last_start is None or t_s - self._last_start >= cfg.cooldown_s
            if sum(self._recent) >= cfg.k and cooled and not left_view:
                self._event_peak = s
                if cfg.confirm_s > 0:
                    self._pending = t_s
                else:
                    self._open_event(t_s)
                    started = True

        if self._in_event:
            state: State = "fall"
        elif self._pending is not None or s >= cfg.exit_threshold:
            state = "watch"
        else:
            state = "normal"
        self._last_out = PolicyOutput(t_s, p, s, state, started, ended, spread)
        return self._last_out

    def finish(self) -> list[AlertEvent]:
        """Close an event still open at the end of a recording and return all events."""
        if self._pending is not None and self._last_t is not None:
            self._open_event(self._last_t)
        if self._in_event and self._last_t is not None:
            self._close_event(self._last_t)
        return self.events


def run_policy(
    config: PolicyConfig,
    times_s: list[float],
    scores: list[float],
    left_view: list[bool] | None = None,
    spread: list[float] | None = None,
) -> list[AlertEvent]:
    """Apply the policy to a whole score sequence and return its events."""
    policy = AlertPolicy(config)
    left = left_view if left_view is not None else [False] * len(times_s)
    spr = spread if spread is not None else [0.0] * len(times_s)
    for t, p, gone, sd in zip(times_s, scores, left, spr, strict=True):
        policy.update(t, p, gone, sd)
    return policy.finish()

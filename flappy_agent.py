from __future__ import annotations

import argparse
import csv
import enum
import json
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Final, NamedTuple

import cv2
import numpy as np
import numpy.typing as npt
from pynput import keyboard, mouse

from action_engine import ActionEngine, ActionEngineError
from auto_roi import detect_game_roi_auto, scale_flappy_params
from vision_buffer import FrameUnavailableError, ScreenSensor

logger: Final = logging.getLogger("flappy_agent")

U8Array = npt.NDArray[np.uint8]
HSV3 = tuple[int, int, int]
HSVBounds = tuple[HSV3, HSV3]

_ns = time.perf_counter_ns
_NEVER: Final = -(1 << 62)
_DEBUG_WINDOW: Final = "flappy_debug"


@dataclass(frozen=True, slots=True)
class AgentConfig:
    roi: dict[str, int] = field(
        default_factory=lambda: {"top": 172, "left": 112, "width": 336, "height": 568}
    )
    ground_top: int = 440
    bird_x0: int = 20
    bird_x1: int = 110
    bird_hsv_lo: HSV3 = (15, 80, 140)
    bird_hsv_hi: HSV3 = (36, 255, 255)
    pipe_hsv_lo: HSV3 = (36, 70, 60)
    pipe_hsv_hi: HSV3 = (82, 255, 255)
    min_bird_pixels: int = 30
    pipe_col_min_frac: float = 0.16
    min_pipe_width: int = 6
    min_gap_px: int = 30
    pipe_release_px: int = 12

    target_fps: float = 60.0
    key: str = "space"
    cooldown_ms: float = 150.0
    idle_cooldown_ms: float = 260.0
    lookahead_ms: float = 75.0
    bias_px: float = 0.0
    gap_margin_px: float = 12.0
    floor_margin_px: float = 10.0
    rise_block_px_s: float = 95.0
    ceiling_margin_px: float = 24.0
    idle_target_frac: float = 0.48
    cruise_band_frac: float = 0.04
    cruise_floor_frac: float = 0.65
    dead_vy_px_s: float = 40.0
    max_obs_age_ms: float = 80.0
    vy_alpha: float = 0.65
    max_dt_s: float = 0.1
    cv_threads: int = 1

    dyn_enabled: bool = True
    g_prior_px_s2: float = 1300.0
    dv_prior_px_s: float = 360.0
    dyn_bound_lo: float = 0.60
    dyn_bound_hi: float = 1.50
    dyn_alpha_g: float = 0.15
    dyn_alpha_dv: float = 0.25
    dyn_guard_extra_ms: float = 120.0
    dyn_min_samples: int = 6
    dyn_min_span_s: float = 0.10
    dyn_arm_vy_px_s: float = 20.0
    dyn_apex_eps_px: float = 3.0
    dyn_min_rise_px: float = 8.0

    play_y0: int = 270
    play_y1: int = 575
    play_ranges: tuple[HSVBounds, ...] = (
        ((38, 95, 110), (88, 255, 255)),
        ((5, 150, 180), (20, 255, 255)),
    )
    play_use_color: bool = True
    play_min_w: int = 60
    play_max_w: int = 250
    play_min_h: int = 24
    play_max_h: int = 120
    play_min_fill: float = 0.65
    play_border_min_frac: float = 0.15
    play_border_max_s: int = 85
    play_border_min_v: int = 175
    play_confirm_frames: int = 2
    play_exit_frames: int = 3
    play_click_stable_frames: int = 2
    play_stable_px: int = 8
    play_lost_timeout_ms: float = 6000.0
    play_template: str | None = None
    tap_template: str | None = None
    tap_search_y0: int = 150
    tap_search_y1: int = 450
    template_threshold: float = 0.80

    ready_window_ms: float = 600.0
    ready_motion_px: float = 14.0
    ready_exit_px: float = 22.0
    click_cooldown_ms: float = 800.0
    click_backoff: float = 1.6
    click_backoff_max_ms: float = 4000.0
    ready_tap_cooldown_ms: float = 600.0
    click_hold_ms: float = 40.0
    episodes: int = 0
    score_pass_margin_px: int = 16
    score_jump_px: int = 60

    def __post_init__(self) -> None:
        w, h = self.roi["width"], self.roi["height"]
        if not 0 <= self.bird_x0 < self.bird_x1 <= w:
            raise ValueError("bird_x0/bird_x1 fuera del ROI")
        if not 0 < self.ground_top <= h:
            raise ValueError("ground_top fuera del ROI")
        if not 0.0 < self.vy_alpha <= 1.0:
            raise ValueError("vy_alpha debe estar en (0, 1]")
        if self.cooldown_ms < 0 or self.max_obs_age_ms <= 0:
            raise ValueError("cooldown_ms / max_obs_age_ms inválidos")
        if not 0 <= self.play_y0 < self.play_y1 <= h:
            raise ValueError("play_y0/play_y1 fuera del ROI")
        if not 0 <= self.tap_search_y0 < self.tap_search_y1 <= h:
            raise ValueError("tap_search_y0/tap_search_y1 fuera del ROI")
        if self.episodes < 0:
            raise ValueError("episodes debe ser >= 0")
        if self.play_confirm_frames < 1 or self.play_exit_frames < 1:
            raise ValueError("play_confirm_frames/play_exit_frames deben ser >= 1")
        if self.g_prior_px_s2 <= 0 or self.dv_prior_px_s <= 0:
            raise ValueError("g_prior_px_s2 y dv_prior_px_s deben ser > 0")
        if not 0.0 < self.dyn_bound_lo < 1.0 < self.dyn_bound_hi:
            raise ValueError("dyn_bound_lo < 1 < dyn_bound_hi")
        if not (0.0 < self.dyn_alpha_g <= 1.0 and 0.0 < self.dyn_alpha_dv <= 1.0):
            raise ValueError("dyn_alpha_* deben estar en (0, 1]")
        if self.click_backoff < 1.0:
            raise ValueError("click_backoff debe ser >= 1")
        if not 0.0 < self.idle_target_frac < 1.0:
            raise ValueError("idle_target_frac debe estar en (0, 1)")


class GameState(enum.Enum):
    GAME_OVER = "GAME_OVER"
    READY = "READY"
    PLAYING = "PLAYING"


class Box(NamedTuple):
    left: int
    top: int
    width: int
    height: int

    @property
    def cx(self) -> int:
        return self.left + self.width // 2

    @property
    def cy(self) -> int:
        return self.top + self.height // 2


class BirdInfo(NamedTuple):
    x: float
    y: float
    left: int
    right: int
    top: int
    bottom: int


class PipeInfo(NamedTuple):
    x_left: int
    x_right: int
    gap_top: float
    gap_bottom: float

    @property
    def gap_center(self) -> float:
        return (self.gap_top + self.gap_bottom) / 2.0


class Perception(NamedTuple):
    bird: BirdInfo | None
    pipe: PipeInfo | None
    next_pipe: PipeInfo | None = None


class Decision(NamedTuple):
    flap: bool
    target_y: float
    y_pred: float
    apex_y: float = 0.0
    reason: str = "hold"


class StepResult(NamedTuple):
    perception: Perception
    vy: float
    decision: Decision | None
    perception_ns: int


class StateReading(NamedTuple):
    state: GameState
    prev: GameState
    play: Box | None


def _runs(mask: npt.NDArray[np.bool_]) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    edges = np.diff(mask.view(np.int8), prepend=0, append=0)
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


class FlappyPerception:
    def __init__(self, cfg: AgentConfig) -> None:
        self._cfg = cfg
        self._x0 = cfg.bird_x0
        self._full_w = cfg.roi["width"]
        self._h = cfg.ground_top
        w = self._full_w - self._x0
        self._bird_w = cfg.bird_x1 - cfg.bird_x0
        self._hsv: U8Array = np.empty((self._h, w, 3), np.uint8)
        self.bird_mask: U8Array = np.empty((self._h, self._bird_w), np.uint8)
        self.pipe_mask: U8Array = np.empty((self._h, w), np.uint8)
        self._bird_lo = np.array(cfg.bird_hsv_lo, np.uint8)
        self._bird_hi = np.array(cfg.bird_hsv_hi, np.uint8)
        self._pipe_lo = np.array(cfg.pipe_hsv_lo, np.uint8)
        self._pipe_hi = np.array(cfg.pipe_hsv_hi, np.uint8)
        self._pipe_col_thr = int(cfg.pipe_col_min_frac * self._h) * 255

    def analyze(self, frame: U8Array) -> Perception:
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("se esperaba un frame BGR (to_gray=False)")
        if frame.shape[1] != self._full_w or frame.shape[0] < self._h:
            raise ValueError(f"tamaño de frame inesperado: {frame.shape}")

        cv2.cvtColor(frame[: self._h, self._x0 :], cv2.COLOR_BGR2HSV, dst=self._hsv)
        bird = self._find_bird()
        bird_ref_x = round(bird.x) if bird is not None else self._x0
        pipe, next_pipe = self._find_pipes(bird_ref_x)
        return Perception(bird, pipe, next_pipe)

    def _find_bird(self) -> BirdInfo | None:
        cv2.inRange(
            self._hsv[:, : self._bird_w], self._bird_lo, self._bird_hi, dst=self.bird_mask
        )
        m = cv2.moments(self.bird_mask, binaryImage=True)
        m00 = m["m00"]
        if m00 < self._cfg.min_bird_pixels:
            return None
        bx, by, bw, bh = cv2.boundingRect(self.bird_mask)
        x0 = self._x0
        return BirdInfo(
            x=m["m10"] / m00 + x0,
            y=m["m01"] / m00,
            left=bx + x0,
            right=bx + bw - 1 + x0,
            top=by,
            bottom=by + bh - 1,
        )

    def _find_pipes(self, bird_x: int) -> tuple[PipeInfo | None, PipeInfo | None]:
        cfg = self._cfg
        cv2.inRange(self._hsv, self._pipe_lo, self._pipe_hi, dst=self.pipe_mask)
        sums = cv2.reduce(self.pipe_mask, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S)[0]
        is_pipe = sums >= self._pipe_col_thr
        if not is_pipe.any():
            return None, None

        starts, ends = _runs(is_pipe)
        x0 = self._x0
        found: list[PipeInfo] = []
        for s, e in zip(starts.tolist(), ends.tolist()):
            pipe_right = e - 1 + x0
            if pipe_right - cfg.pipe_release_px < bird_x or e - s < cfg.min_pipe_width:
                continue
            xc = (s + e - 1) // 2
            band = self.pipe_mask[:, max(xc - 1, s) : min(xc + 2, e)]
            col = cv2.reduce(band, 1, cv2.REDUCE_MAX)[:, 0]
            gs, ge = _runs(col == 0)
            if gs.size == 0:
                continue
            lens = ge - gs
            k = int(lens.argmax())
            if lens[k] < cfg.min_gap_px:
                continue
            found.append(PipeInfo(s + x0, pipe_right, float(gs[k]), float(ge[k])))
            if len(found) == 2:
                break

        first = found[0] if len(found) >= 1 else None
        second = found[1] if len(found) >= 2 else None
        return first, second


class DynamicsEstimator:
    _IDLE: Final = 0
    _ARMED: Final = 1
    _ARM_TIMEOUT_S: Final = 1.2
    _SEG_MAX: Final = 40

    def __init__(self, cfg: AgentConfig) -> None:
        self._cfg = cfg
        self.enabled = cfg.dyn_enabled
        self.g = cfg.g_prior_px_s2
        self.dv = cfg.dv_prior_px_s
        self._g_min = cfg.g_prior_px_s2 * cfg.dyn_bound_lo
        self._g_max = cfg.g_prior_px_s2 * cfg.dyn_bound_hi
        self._dv_min = cfg.dv_prior_px_s * cfg.dyn_bound_lo
        self._dv_max = cfg.dv_prior_px_s * cfg.dyn_bound_hi
        self._guard_s = (cfg.lookahead_ms + cfg.dyn_guard_extra_ms) / 1000.0
        self.g_updates = 0
        self.dv_updates = 0
        self.g_rejected = 0
        self.dv_rejected = 0

        self._last_tap_s = -1e18
        self._prev_y = 0.0
        self._have_prev = False
        self._n = 0
        self._t0 = 0.0
        self._t_last = 0.0
        self._st = 0.0
        self._sv = 0.0
        self._stt = 0.0
        self._stv = 0.0
        self._state = self._IDLE
        self._y_max = 0.0
        self._y_min = 0.0
        self._arm_s = 0.0

    @property
    def rise_px(self) -> float:
        return self.dv * self.dv / (2.0 * self.g)

    def reset_tracking(self) -> None:
        self._discard_segment()
        self._state = self._IDLE
        self._have_prev = False

    def on_tap(self, now_s: float, vy: float) -> None:
        if not self.enabled:
            return
        self._close_segment()
        self._last_tap_s = now_s
        if self._have_prev and vy >= -self._cfg.dyn_arm_vy_px_s:
            self._state = self._ARMED
            self._y_max = self._y_min = self._prev_y
            self._arm_s = now_s
        else:
            self._state = self._IDLE

    def observe(self, ts_s: float, y: float, v: float | None) -> None:
        if not self.enabled:
            return
        if v is None:
            self._discard_segment()
            self._state = self._IDLE
        elif ts_s - self._last_tap_s >= self._guard_s:
            if self._n == 0:
                self._t0 = ts_s
            t = ts_s - self._t0
            self._n += 1
            self._st += t
            self._sv += v
            self._stt += t * t
            self._stv += t * v
            self._t_last = t
            if self._n >= self._SEG_MAX:
                self._close_segment()
        if self._state == self._ARMED:
            self._track_rise(ts_s, y)
        self._prev_y = y
        self._have_prev = True

    def _discard_segment(self) -> None:
        self._n = 0
        self._st = self._sv = self._stt = self._stv = 0.0

    def _close_segment(self) -> None:
        n = self._n
        if n >= self._cfg.dyn_min_samples and self._t_last >= self._cfg.dyn_min_span_s:
            den = n * self._stt - self._st * self._st
            if den > 1e-9:
                g_seg = (n * self._stv - self._st * self._sv) / den
                if self._g_min <= g_seg <= self._g_max:
                    self.g += self._cfg.dyn_alpha_g * (g_seg - self.g)
                    self.g_updates += 1
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug("g_seg=%.0f -> g_hat=%.0f px/s2 (n=%d)", g_seg, self.g, n)
                else:
                    self.g_rejected += 1
        self._discard_segment()

    def _track_rise(self, ts_s: float, y: float) -> None:
        cfg = self._cfg
        if ts_s - self._arm_s > self._ARM_TIMEOUT_S:
            self._state = self._IDLE
            return
        if y > self._y_max:
            self._y_max = y
            self._y_min = y
        elif y < self._y_min:
            self._y_min = y
        elif y - self._y_min >= cfg.dyn_apex_eps_px and self._y_max - self._y_min >= cfg.dyn_min_rise_px:
            rise = self._y_max - self._y_min
            dv_obs = math.sqrt(2.0 * self.g * rise)
            if self._dv_min <= dv_obs <= self._dv_max:
                self.dv += cfg.dyn_alpha_dv * (dv_obs - self.dv)
                self.dv_updates += 1
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug("rise=%.1f dv_obs=%.0f -> dv_hat=%.0f px/s", rise, dv_obs, self.dv)
            else:
                self.dv_rejected += 1
            self._state = self._IDLE


class FlappyPolicy:
    def __init__(self, cfg: AgentConfig, dynamics: DynamicsEstimator | None = None) -> None:
        self._cfg = cfg
        self._dyn = dynamics if dynamics is not None else DynamicsEstimator(cfg)
        self._cooldown_ns = int(cfg.cooldown_ms * 1e6)
        self._idle_cooldown_ns = int(max(cfg.cooldown_ms, cfg.idle_cooldown_ms) * 1e6)
        self._lookahead_s = cfg.lookahead_ms / 1000.0
        gt = cfg.ground_top
        self._idle_target = cfg.idle_target_frac * gt
        self._band_hi_y = (cfg.idle_target_frac + cfg.cruise_band_frac) * gt
        self._cruise_floor_y = cfg.cruise_floor_frac * gt
        self._last_flap_ns = _NEVER

    def target_for(self, pipe: PipeInfo | None) -> float:
        if pipe is None:
            return self._idle_target
        cfg = self._cfg
        lo = pipe.gap_top + cfg.gap_margin_px
        hi = pipe.gap_bottom - cfg.floor_margin_px
        if lo > hi:
            return pipe.gap_center
        return min(max(pipe.gap_center + cfg.bias_px, lo), hi)

    def decide(
        self,
        bird_x: float,
        bird_y: float,
        vy: float,
        pipe: PipeInfo | None,
        next_pipe: PipeInfo | None,
        now_ns: int,
    ) -> Decision:
        cfg = self._cfg
        dyn = self._dyn
        look = self._lookahead_s
        y_pred = bird_y + vy * look + 0.5 * dyn.g * look * look
        rise = dyn.rise_px
        apex = y_pred - rise

        if pipe is None:
            # Sin tubería visible: mantener altura estable sin aleteos frenéticos
            target_y = self._band_hi_y
            cd_ns = self._idle_cooldown_ns
            if bird_y >= self._cruise_floor_y and y_pred > target_y:
                need_flap = True
            else:
                need_flap = y_pred > target_y
        else:
            target_y = self.target_for(pipe)
            if next_pipe is not None and bird_x >= (pipe.x_left + pipe.x_right) * 0.5:
                next_target = self.target_for(next_pipe)
                lo = pipe.gap_top + cfg.gap_margin_px
                hi = pipe.gap_bottom - cfg.floor_margin_px
                if lo <= hi:
                    target_y = min(max(0.5 * target_y + 0.5 * next_target, lo), hi)
            cd_ns = self._cooldown_ns
            need_flap = y_pred > target_y

        if not need_flap:
            reason = "hold"
        elif bird_y <= cfg.ceiling_margin_px or apex < cfg.ceiling_margin_px * 0.5:
            reason = "ceiling"
        elif vy <= -cfg.rise_block_px_s:
            reason = "rising"
        elif now_ns - self._last_flap_ns < cd_ns:
            reason = "cooldown"
        else:
            reason = "flap"

        return Decision(reason == "flap", target_y, y_pred, apex, reason)

    def mark_flap(self, now_ns: int) -> None:
        self._last_flap_ns = now_ns


class FlappyBrain:
    def __init__(self, cfg: AgentConfig) -> None:
        self._cfg = cfg
        self.perception = FlappyPerception(cfg)
        self.dynamics = DynamicsEstimator(cfg)
        self.policy = FlappyPolicy(cfg, self.dynamics)
        self._prev_y: float | None = None
        self._prev_ts = 0.0
        self._vy = 0.0

    def reset(self) -> None:
        self._prev_y = None
        self._vy = 0.0
        self.dynamics.reset_tracking()

    def notify_tap(self, now_ns: int) -> None:
        self.policy.mark_flap(now_ns)
        self.dynamics.on_tap(now_ns / 1e9, self._vy)

    def step(self, frame: U8Array, ts_s: float, now_ns: int) -> StepResult:
        t0 = _ns()
        perc = self.perception.analyze(frame)
        t_perc = _ns() - t0

        bird = perc.bird
        if bird is None:
            self.reset()
            return StepResult(perc, 0.0, None, t_perc)

        cfg = self._cfg
        dt = ts_s - self._prev_ts
        inst: float | None = None
        if self._prev_y is not None and 0.0 < dt <= cfg.max_dt_s:
            inst = (bird.y - self._prev_y) / dt
            self._vy = cfg.vy_alpha * inst + (1.0 - cfg.vy_alpha) * self._vy
        else:
            self._vy = 0.0
        self._prev_y = bird.y
        self._prev_ts = ts_s
        self.dynamics.observe(ts_s, bird.y, inst)

        decision = self.policy.decide(bird.x, bird.y, self._vy, perc.pipe, perc.next_pipe, now_ns)
        return StepResult(perc, self._vy, decision, t_perc)


class TemplateMatcher:
    def __init__(self, path: str, y0: int, y1: int, width: int, threshold: float) -> None:
        tpl = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
        if tpl is None:
            raise ValueError(f"no se pudo leer la plantilla: {path}")
        if tpl.shape[0] > y1 - y0 or tpl.shape[1] > width:
            raise ValueError(f"plantilla mayor que su región de búsqueda: {path}")
        self._tpl: U8Array = tpl
        self._y0 = y0
        self._y1 = y1
        self._thr = threshold
        self.score = 0.0

    def match(self, frame: U8Array) -> Box | None:
        gray = cv2.cvtColor(frame[self._y0 : self._y1], cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray, self._tpl, cv2.TM_CCOEFF_NORMED)
        _, best, _, loc = cv2.minMaxLoc(res)
        self.score = float(best)
        if not best >= self._thr:
            return None
        h, w = self._tpl.shape
        return Box(loc[0], loc[1] + self._y0, w, h)


class GameStateDetector:
    def __init__(self, cfg: AgentConfig) -> None:
        self._cfg = cfg
        self.y0 = cfg.play_y0
        self.y1 = cfg.play_y1
        width = cfg.roi["width"]
        rows = self.y1 - self.y0
        self._hsv: U8Array = np.empty((rows, width, 3), np.uint8)
        self.play_mask: U8Array = np.zeros((rows, width), np.uint8)
        self._tmp: U8Array = np.empty((rows, width), np.uint8)
        self._ranges = tuple(
            (np.array(lo, np.uint8), np.array(hi, np.uint8)) for lo, hi in cfg.play_ranges
        )
        self._min_pixels = max(1, int(0.6 * cfg.play_min_w * cfg.play_min_h * cfg.play_min_fill))
        self._use_color = cfg.play_use_color
        self._play_tpl = (
            TemplateMatcher(cfg.play_template, self.y0, self.y1, width, cfg.template_threshold)
            if cfg.play_template
            else None
        )
        self._tap_tpl = (
            TemplateMatcher(
                cfg.tap_template, cfg.tap_search_y0, cfg.tap_search_y1, width, cfg.template_threshold
            )
            if cfg.tap_template
            else None
        )
        self._window_ns = int(cfg.ready_window_ms * 1e6)
        self._lost_timeout_ns = int(cfg.play_lost_timeout_ms * 1e6)

        self.state = GameState.READY
        self.raw_play: Box | None = None
        self._prev_raw: Box | None = None
        self._hits = 0
        self._misses = 0
        self._stable = 0
        self._lost_since_ns = 0
        self._ready_ref: float | None = None
        self._window: deque[tuple[int, float]] = deque()

    def update(
        self, frame: U8Array, bird: BirdInfo | None, pipe: PipeInfo | None, now_ns: int
    ) -> StateReading:
        cfg = self._cfg
        prev = self.state
        play = self._detect_play(frame, prev)
        self.raw_play = play
        if play is not None:
            self._hits += 1
            self._misses = 0
            last = self._prev_raw
            if (
                last is not None
                and abs(play.cx - last.cx) <= cfg.play_stable_px
                and abs(play.cy - last.cy) <= cfg.play_stable_px
            ):
                self._stable += 1
            else:
                self._stable = 1
        else:
            if self._misses == 0:
                self._lost_since_ns = now_ns
            self._hits = 0
            self._stable = 0
            self._misses += 1
        self._prev_raw = play

        state = prev
        if prev is GameState.GAME_OVER:
            if self._misses >= cfg.play_exit_frames and self._left_game_over(bird, pipe, now_ns):
                state = GameState.READY
                self._enter_ready(None)
        elif self._hits >= cfg.play_confirm_frames:
            state = GameState.GAME_OVER
            self._window.clear()
        elif prev is GameState.READY:
            state = self._update_ready(frame, bird, pipe)
        else:
            state = self._update_playing(frame, bird, pipe, now_ns)

        self.state = state
        clickable = (
            state is GameState.GAME_OVER
            and play is not None
            and self._stable >= cfg.play_click_stable_frames
        )
        return StateReading(state, prev, play if clickable else None)

    def _left_game_over(self, bird: BirdInfo | None, pipe: PipeInfo | None, now_ns: int) -> bool:
        if pipe is not None:
            return False
        if bird is not None and bird.bottom < self._cfg.ground_top - 8:
            return True
        return now_ns - self._lost_since_ns >= self._lost_timeout_ns

    def _enter_ready(self, ref_y: float | None) -> None:
        self._ready_ref = ref_y
        self._window.clear()

    def _tap_seen(self, frame: U8Array, pipe: PipeInfo | None) -> bool:
        if self._tap_tpl is None or pipe is not None:
            return False
        return self._tap_tpl.match(frame) is not None

    def _update_ready(
        self, frame: U8Array, bird: BirdInfo | None, pipe: PipeInfo | None
    ) -> GameState:
        if self._tap_seen(frame, pipe):
            if bird is not None:
                self._ready_ref = bird.y
            return GameState.READY
        grounded = bird is not None and bird.bottom >= self._cfg.ground_top - 8
        if pipe is not None:
            if bird is None or grounded:
                return GameState.READY
            self._window.clear()
            return GameState.PLAYING
        if bird is None:
            return GameState.READY
        ref = self._ready_ref
        if ref is None:
            self._ready_ref = bird.y
            return GameState.READY
        if abs(bird.y - ref) > self._cfg.ready_exit_px:
            self._window.clear()
            return GameState.PLAYING
        self._ready_ref = ref + 0.1 * (bird.y - ref)
        return GameState.READY

    def _update_playing(
        self, frame: U8Array, bird: BirdInfo | None, pipe: PipeInfo | None, now_ns: int
    ) -> GameState:
        cfg = self._cfg
        win = self._window
        if pipe is not None or bird is None or bird.bottom >= cfg.ground_top - 8:
            win.clear()
            return GameState.PLAYING
        if self._tap_seen(frame, pipe):
            self._enter_ready(bird.y)
            return GameState.READY

        win.append((now_ns, bird.y))
        horizon = now_ns - self._window_ns
        while win[0][0] < horizon:
            win.popleft()
        if win[-1][0] - win[0][0] < 0.85 * self._window_ns:
            return GameState.PLAYING
        ys = [y for _, y in win]
        if max(ys) - min(ys) <= cfg.ready_motion_px:
            self._enter_ready(sum(ys) / len(ys))
            return GameState.READY
        return GameState.PLAYING

    def _detect_play(self, frame: U8Array, prev: GameState) -> Box | None:
        box = self._detect_play_color(frame) if self._use_color else None
        if box is None and self._play_tpl is not None:
            if not self._use_color or prev is GameState.GAME_OVER:
                box = self._play_tpl.match(frame)
        return box

    def _detect_play_color(self, frame: U8Array) -> Box | None:
        cfg = self._cfg
        cv2.cvtColor(frame[self.y0 : self.y1], cv2.COLOR_BGR2HSV, dst=self._hsv)
        for i, (lo, hi) in enumerate(self._ranges):
            if i == 0:
                cv2.inRange(self._hsv, lo, hi, dst=self.play_mask)
            else:
                cv2.inRange(self._hsv, lo, hi, dst=self._tmp)
                cv2.bitwise_or(self.play_mask, self._tmp, dst=self.play_mask)
        if cv2.countNonZero(self.play_mask) < self._min_pixels:
            return None

        contours, _ = cv2.findContours(self.play_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best: Box | None = None
        best_area = 0.0
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if not (cfg.play_min_w <= w <= cfg.play_max_w and cfg.play_min_h <= h <= cfg.play_max_h):
                continue
            area = float(cv2.contourArea(c))
            if area / (w * h) < cfg.play_min_fill or area <= best_area:
                continue
            if self._light_border_frac(x, y, w, h) < cfg.play_border_min_frac:
                continue
            best, best_area = Box(x, y + self.y0, w, h), area
        return best

    def _light_border_frac(self, x: int, y: int, w: int, h: int) -> float:
        cfg = self._cfg
        if cfg.play_border_min_frac <= 0.0:
            return 1.0
        m = 3
        rows, cols = self._hsv.shape[:2]
        xa, ya = max(x - m, 0), max(y - m, 0)
        xb, yb = min(x + w + m, cols), min(y + h + m, rows)
        sub = self._hsv[ya:yb, xa:xb]
        light = (sub[..., 1] < cfg.play_border_max_s) & (sub[..., 2] > cfg.play_border_min_v)
        inner = light[y - ya : y - ya + h, x - xa : x - xa + w]
        ring_total = light.size - inner.size
        if ring_total <= 0:
            return 0.0
        return float(int(light.sum()) - int(inner.sum())) / ring_total


class InterfaceDriver:
    def __init__(
        self,
        cfg: AgentConfig,
        engine: ActionEngine,
        mouse_ctl: mouse.Controller | None = None,
    ) -> None:
        self._cfg = cfg
        self._engine = engine
        self._mouse = mouse_ctl if mouse_ctl is not None else mouse.Controller()
        self._click_base_ns = cfg.click_cooldown_ms * 1e6
        self._click_max_ns = max(cfg.click_backoff_max_ms, cfg.click_cooldown_ms) * 1e6
        self._tap_cd_ns = int(cfg.ready_tap_cooldown_ms * 1e6)
        self._last_click_ns = _NEVER
        self._last_tap_ns = _NEVER
        self._attempts = 0

    def reset_backoff(self) -> None:
        self._attempts = 0

    def click_cooldown_ns(self) -> int:
        if self._attempts <= 0:
            return 0
        cd = self._click_base_ns * self._cfg.click_backoff ** (self._attempts - 1)
        return int(min(cd, self._click_max_ns))

    def click_roi(self, cx: int, cy: int, now_ns: int) -> bool:
        roi = self._cfg.roi
        if not (0 <= cx < roi["width"] and 0 <= cy < roi["height"]):
            return False
        if now_ns - self._last_click_ns < self.click_cooldown_ns():
            return False
        self._last_click_ns = now_ns
        self._attempts += 1
        self._mouse.position = (roi["left"] + cx, roi["top"] + cy)
        self._engine.press_key("mouse_left", self._cfg.click_hold_ms)
        return True

    def tap(self, now_ns: int) -> bool:
        if now_ns - self._last_tap_ns < self._tap_cd_ns:
            return False
        self._last_tap_ns = now_ns
        self._engine.tap_key(self._cfg.key)
        return True


@dataclass(frozen=True, slots=True)
class EpisodeRecord:
    index: int
    duration_s: float
    score_est: int
    taps: int
    completed: bool
    g_hat: float = 0.0
    dv_hat: float = 0.0


class EpisodeTracker:
    def __init__(self, cfg: AgentConfig) -> None:
        self._margin = cfg.score_pass_margin_px
        self._jump = cfg.score_jump_px
        self.active = False
        self.score = 0
        self.taps = 0
        self._start_ns = 0
        self._prev_pipe: PipeInfo | None = None

    def start(self, now_ns: int) -> None:
        self.active = True
        self.score = 0
        self.taps = 0
        self._start_ns = now_ns
        self._prev_pipe = None

    def discard(self) -> None:
        self.active = False
        self._prev_pipe = None

    def update(self, pipe: PipeInfo | None, bird_x: int) -> None:
        prev = self._prev_pipe
        if prev is not None:
            if pipe is None:
                if prev.x_right - bird_x <= self._margin:
                    self.score += 1
            elif pipe.x_left > prev.x_left + self._jump:
                self.score += 1
        self._prev_pipe = pipe

    def finish(
        self, now_ns: int, index: int, completed: bool, g_hat: float = 0.0, dv_hat: float = 0.0
    ) -> EpisodeRecord:
        rec = EpisodeRecord(
            index, (now_ns - self._start_ns) / 1e9, self.score, self.taps, completed, g_hat, dv_hat
        )
        self.discard()
        return rec


class Telemetry:
    def __init__(self) -> None:
        self.cycle_ns: list[int] = []
        self.perception_ns: list[int] = []
        self.detector_ns: list[int] = []
        self.age_ms: list[float] = []
        self.episodes: list[EpisodeRecord] = []
        self.reasons: dict[str, int] = {}
        self.first_ns = 0
        self.last_ns = 0
        self.taps = 0
        self.ready_taps = 0
        self.clicks = 0
        self.play_hidden = 0
        self.stale = 0
        self.no_bird = 0
        self.no_pipe = 0
        self.dropped = 0
        self.errors = 0
        self.action_errors = 0
        self.g_hat = 0.0
        self.dv_hat = 0.0
        self.rise_hat = 0.0
        self.g_updates = 0
        self.dv_updates = 0
        self.g_rejected = 0
        self.dv_rejected = 0

    def sync_dynamics(self, dyn: DynamicsEstimator) -> None:
        self.g_hat = dyn.g
        self.dv_hat = dyn.dv
        self.rise_hat = dyn.rise_px
        self.g_updates = dyn.g_updates
        self.dv_updates = dyn.dv_updates
        self.g_rejected = dyn.g_rejected
        self.dv_rejected = dyn.dv_rejected

    def record(
        self, cycle_ns: int, perception_ns: int, detector_ns: int, age_ms: float, now_ns: int
    ) -> None:
        if not self.first_ns:
            self.first_ns = now_ns
        self.last_ns = now_ns
        self.cycle_ns.append(cycle_ns)
        self.perception_ns.append(perception_ns)
        self.detector_ns.append(detector_ns)
        self.age_ms.append(age_ms)

    @staticmethod
    def _line(label: str, values: list[float], unit: str) -> str:
        if not values:
            return f"  {label:<24}: sin datos"
        p50, p99 = np.percentile(values, [50, 99])
        return f"  {label:<24}: p50={p50:8.3f} p99={p99:8.3f} max={max(values):8.3f} {unit}"

    def report(self) -> str:
        n = len(self.cycle_ns)
        span_s = (self.last_ns - self.first_ns) / 1e9
        fps = (n - 1) / span_s if n > 1 and span_s > 0 else 0.0
        lines = [
            "=== Telemetría flappy_agent ===",
            f"  ciclos procesados       : {n} en {span_s:.2f} s",
            f"  FPS efectivos (decisión): {fps:.1f}",
            self._line("ciclo total", [v / 1e6 for v in self.cycle_ns], "ms"),
            self._line("percepción", [v / 1e6 for v in self.perception_ns], "ms"),
            self._line("detector de estado", [v / 1e6 for v in self.detector_ns], "ms"),
            self._line("edad frame decisión", self.age_ms, "ms"),
            f"  dinámica estimada       : g≈{self.g_hat:.0f} px/s² (n={self.g_updates}, "
            f"rech={self.g_rejected}) | Δv≈{self.dv_hat:.0f} px/s (n={self.dv_updates}, "
            f"rech={self.dv_rejected}) | subida≈{self.rise_hat:.1f} px",
            f"  taps={self.taps} taps_READY={self.ready_taps} clics_PLAY={self.clicks} "
            f"PLAY_oculto={self.play_hidden} stale={self.stale} sin_pájaro={self.no_bird} "
            f"sin_tubería={self.no_pipe}",
            "  decisiones              : "
            + (" ".join(f"{k}={v}" for k, v in sorted(self.reasons.items())) or "sin datos"),
            f"  frames_perdidos={self.dropped} errores_percepción={self.errors} "
            f"errores_acción={self.action_errors}",
        ]
        done = [e for e in self.episodes if e.completed]
        lines.append(f"  episodios completados   : {len(done)}")
        for e in self.episodes:
            tag = "" if e.completed else " (incompleto)"
            lines.append(
                f"    #{e.index}: {e.duration_s:7.2f} s | score≈{e.score_est:3d} | taps={e.taps} "
                f"| g≈{e.g_hat:.0f} Δv≈{e.dv_hat:.0f}{tag}"
            )
        if done:
            scores = [e.score_est for e in done]
            lines.append(
                f"    promedio: {np.mean([e.duration_s for e in done]):.2f} s, "
                f"score≈{np.mean(scores):.1f} (máx {max(scores)})"
            )
        return "\n".join(lines)

    def write_csv(self, path: str, run_delay_ms: float) -> None:
        columns = (
            "run_delay_ms",
            "episode",
            "completed",
            "duration_s",
            "score_est",
            "taps",
            "g_hat",
            "dv_hat",
            "fps_eff",
            "cycle_p50_ms",
            "cycle_p99_ms",
            "perc_p50_ms",
            "perc_p99_ms",
            "age_p50_ms",
            "age_p99_ms",
            "dropped",
            "stale",
            "play_hidden",
            "action_errors",
        )
        span_s = (self.last_ns - self.first_ns) / 1e9 if self.first_ns else 0.0
        fps_eff = (len(self.cycle_ns) - 1) / span_s if len(self.cycle_ns) > 1 and span_s > 0 else 0.0

        def percentile(values: list[float], percentile_value: float) -> float:
            return float(np.percentile(values, percentile_value)) if values else 0.0

        telemetry = {
            "run_delay_ms": run_delay_ms,
            "fps_eff": fps_eff,
            "cycle_p50_ms": percentile([v / 1e6 for v in self.cycle_ns], 50),
            "cycle_p99_ms": percentile([v / 1e6 for v in self.cycle_ns], 99),
            "perc_p50_ms": percentile([v / 1e6 for v in self.perception_ns], 50),
            "perc_p99_ms": percentile([v / 1e6 for v in self.perception_ns], 99),
            "age_p50_ms": percentile(self.age_ms, 50),
            "age_p99_ms": percentile(self.age_ms, 99),
            "dropped": self.dropped,
            "stale": self.stale,
            "play_hidden": self.play_hidden,
            "action_errors": self.action_errors,
        }
        episodes = self.episodes or [
            EpisodeRecord(0, span_s, 0, self.taps, False, self.g_hat, self.dv_hat)
        ]
        with Path(path).open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=columns)
            writer.writeheader()
            for episode in episodes:
                writer.writerow(
                    {
                        **telemetry,
                        "episode": episode.index,
                        "completed": episode.completed,
                        "duration_s": episode.duration_s,
                        "score_est": episode.score_est,
                        "taps": episode.taps,
                        "g_hat": episode.g_hat,
                        "dv_hat": episode.dv_hat,
                    }
                )


class FlappyAgent:
    def __init__(
        self,
        config: AgentConfig | None = None,
        debug_view: bool = False,
        *,
        sensor: ScreenSensor | None = None,
        engine: ActionEngine | None = None,
        mouse_ctl: mouse.Controller | None = None,
        inject_delay_ms: float = 0.0,
    ) -> None:
        if not math.isfinite(inject_delay_ms) or inject_delay_ms < 0:
            raise ValueError("inject_delay_ms debe ser finito y >= 0")
        self._cfg = config or AgentConfig()
        self._debug = debug_view
        self._inject_delay_ms = inject_delay_ms
        self._sensor = sensor or ScreenSensor(
            self._cfg.roi, to_gray=False, target_fps=self._cfg.target_fps
        )
        self._engine = engine or ActionEngine()
        self._driver = InterfaceDriver(self._cfg, self._engine, mouse_ctl)
        self._brain = FlappyBrain(self._cfg)
        self._detector = GameStateDetector(self._cfg)
        self._episode = EpisodeTracker(self._cfg)
        self._tel = Telemetry()
        self._stop_event = threading.Event()
        self._consecutive_errors = 0
        self._timer_lock = threading.Lock()
        self._pending_timers: set[threading.Timer] = set()

    @property
    def telemetry(self) -> Telemetry:
        return self._tel

    def run(self, duration_s: float | None = None, start_delay_s: float = 3.0) -> Telemetry:
        cv2.setNumThreads(self._cfg.cv_threads)
        listener = self._start_listener()
        try:
            self._sensor.start()
            self._engine.start()
            if self._debug:
                self._open_debug_window()
            limit = self._cfg.episodes
            print(
                f"Autónomo en {start_delay_s:.1f}s ({'infinito' if limit == 0 else f'{limit} episodios'}). "
                "Enfoca el juego. Salir: 'q', Esc o Ctrl+C."
            )
            if start_delay_s > 0 and self._stop_event.wait(start_delay_s):
                return self._tel
            if not self._sensor.wait_for_first_frame(2.0):
                raise RuntimeError(f"sin primer fotograma: {self._sensor.last_error!r}")
            self._loop(duration_s)
        except KeyboardInterrupt:
            logger.info("interrumpido por Ctrl+C")
        finally:
            self._shutdown(listener)
            print(self._tel.report())
        return self._tel

    def _loop(self, duration_s: float | None) -> None:
        cfg = self._cfg
        sensor, tel = self._sensor, self._tel
        stop = self._stop_event
        last_id = 0
        t_begin = time.perf_counter()

        while not stop.is_set():
            if duration_s is not None and time.perf_counter() - t_begin >= duration_s:
                break
            try:
                obs = sensor.get_latest_frame()
            except FrameUnavailableError:
                obs = None
            if obs is None or obs.frame_id == last_id:
                if not sensor.is_running:
                    raise RuntimeError(f"sensor detenido: {sensor.last_error!r}")
                time.sleep(0.0005)
                continue

            t0 = _ns()
            if last_id:
                tel.dropped += obs.frame_id - last_id - 1
            last_id = obs.frame_id

            if sensor.is_frame_stale(obs, cfg.max_obs_age_ms):
                tel.stale += 1
                self._brain.reset()
                continue
            self._cycle(obs.frame, obs.timestamp, t0, obs.age_ms)

    def _cycle(self, frame: U8Array, ts_s: float, t0: int, age_ms: float) -> None:
        tel = self._tel
        try:
            result = self._brain.step(frame, ts_s, t0)
            t_det = _ns()
            bird, pipe, _ = result.perception
            reading = self._detector.update(frame, bird, pipe, t0)
            det_ns = _ns() - t_det
            self._consecutive_errors = 0
        except (cv2.error, ValueError) as exc:
            tel.errors += 1
            self._consecutive_errors += 1
            logger.warning("fallo de percepción: %r", exc)
            if self._consecutive_errors >= 100:
                raise RuntimeError("demasiados fallos de percepción consecutivos") from exc
            return

        if reading.state is not reading.prev:
            self._on_transition(reading, t0)
        if not self._stop_event.is_set():
            if reading.state is GameState.PLAYING:
                self._act_playing(result, t0)
            elif reading.state is GameState.READY:
                if self._ui_action(self._driver.tap, t0):
                    tel.ready_taps += 1
                    self._brain.notify_tap(t0)
            elif reading.play is None:
                tel.play_hidden += 1
            elif self._ui_action(self._driver.click_roi, reading.play.cx, reading.play.cy, t0):
                tel.clicks += 1

        t1 = _ns()
        tel.record(t1 - t0, result.perception_ns, det_ns, age_ms, t1)
        if self._debug:
            self._show_debug(frame, result, reading)

    def _ui_action(self, fn: Callable[..., bool], *args: int) -> bool:
        try:
            return fn(*args)
        except (ActionEngineError, OSError, ValueError) as exc:
            self._tel.action_errors += 1
            logger.warning("acción de interfaz fallida: %r", exc)
            return False

    def _on_transition(self, reading: StateReading, now_ns: int) -> None:
        cfg, tel = self._cfg, self._tel
        logger.info("estado %s -> %s", reading.prev.name, reading.state.name)
        self._brain.reset()
        if reading.prev is GameState.GAME_OVER:
            self._driver.reset_backoff()
        if reading.state is GameState.PLAYING:
            if not self._episode.active:
                self._episode.start(now_ns)
        elif reading.state is GameState.GAME_OVER:
            if self._episode.active:
                dyn = self._brain.dynamics
                rec = self._episode.finish(now_ns, len(tel.episodes) + 1, True, dyn.g, dyn.dv)
                tel.episodes.append(rec)
                logger.info(
                    "episodio %d: %.2f s, score≈%d, taps=%d, g≈%.0f, Δv≈%.0f",
                    rec.index, rec.duration_s, rec.score_est, rec.taps, rec.g_hat, rec.dv_hat,
                )
                if cfg.episodes > 0 and len(tel.episodes) >= cfg.episodes:
                    self._stop_event.set()
        else:
            self._episode.discard()

    def _act_playing(self, result: StepResult, now_ns: int) -> None:
        tel, cfg = self._tel, self._cfg
        bird, pipe, _ = result.perception
        if bird is None:
            tel.no_bird += 1
            return
        if pipe is None:
            tel.no_pipe += 1
        self._episode.update(pipe, round(bird.x))

        decision = result.decision
        if decision is None:
            return
        reason = decision.reason
        flap = decision.flap
        if flap and bird.bottom >= cfg.ground_top - 6 and abs(result.vy) < cfg.dead_vy_px_s:
            flap = False
            reason = "dead"
        tel.reasons[reason] = tel.reasons.get(reason, 0) + 1
        if not flap:
            return
        if self._inject_delay_ms > 0:
            self._schedule_delayed_tap(cfg.key)
            self._brain.notify_tap(now_ns)
            tel.taps += 1
            self._episode.taps += 1
        else:
            try:
                self._engine.tap_key(cfg.key)
            except ActionEngineError as exc:
                tel.action_errors += 1
                logger.warning("acción rechazada: %s", exc)
            else:
                self._brain.notify_tap(now_ns)
                tel.taps += 1
                self._episode.taps += 1

    def _schedule_delayed_tap(self, key: str) -> None:
        timer: threading.Timer

        def dispatch() -> None:
            try:
                self._engine.tap_key(key)
            except ActionEngineError as exc:
                self._tel.action_errors += 1
                logger.warning("acción retrasada rechazada: %s", exc)
            finally:
                with self._timer_lock:
                    self._pending_timers.discard(timer)

        timer = threading.Timer(self._inject_delay_ms / 1000.0, dispatch)
        timer.daemon = True
        with self._timer_lock:
            self._pending_timers.add(timer)
            timer.start()

    def _start_listener(self) -> keyboard.Listener | None:
        def on_press(key: keyboard.Key | keyboard.KeyCode | None) -> None:
            if key == keyboard.Key.esc or (
                isinstance(key, keyboard.KeyCode) and key.char in ("q", "Q")
            ):
                self._stop_event.set()

        try:
            listener = keyboard.Listener(on_press=on_press)
            listener.start()
            return listener
        except Exception:
            logger.warning("listener global no disponible; usa Ctrl+C para salir")
            return None

    def _open_debug_window(self) -> None:
        try:
            cv2.namedWindow(_DEBUG_WINDOW, cv2.WINDOW_AUTOSIZE)
            cv2.moveWindow(_DEBUG_WINDOW, 1000, 200)
        except cv2.error:
            logger.warning("debug_view no disponible (¿opencv-python-headless?)")
            self._debug = False

    def _show_debug(self, frame: U8Array, res: StepResult, reading: StateReading) -> None:
        try:
            cv2.imshow(_DEBUG_WINDOW, self._render_debug(frame, res, reading))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                self._stop_event.set()
        except cv2.error:
            logger.warning("fallo en debug_view; desactivado")
            self._debug = False

    def _render_debug(self, frame: U8Array, res: StepResult, reading: StateReading) -> U8Array:
        cfg = self._cfg
        det = self._detector
        dyn = self._brain.dynamics
        img = frame.copy()
        w = img.shape[1]
        gt, x0, x1 = cfg.ground_top, cfg.bird_x0, cfg.bird_x1

        cv2.line(img, (0, gt), (w - 1, gt), (255, 0, 255), 1)
        cv2.rectangle(img, (x0, 0), (x1, gt), (90, 90, 90), 1)
        cv2.line(img, (0, det.y0), (w - 1, det.y0), (0, 128, 255), 1)
        cv2.line(img, (0, det.y1), (w - 1, det.y1), (0, 128, 255), 1)

        bird, pipe, next_pipe = res.perception
        if bird is not None:
            cv2.rectangle(img, (bird.left, bird.top), (bird.right, bird.bottom), (0, 255, 255), 1)
            cv2.circle(img, (round(bird.x), round(bird.y)), 3, (0, 0, 255), -1)
        if pipe is not None:
            cv2.rectangle(img, (pipe.x_left, 0), (pipe.x_right, gt), (0, 200, 0), 1)
            cv2.rectangle(
                img,
                (pipe.x_left, round(pipe.gap_top)),
                (pipe.x_right, round(pipe.gap_bottom)),
                (255, 255, 0),
                1,
            )
        if next_pipe is not None:
            cv2.rectangle(
                img,
                (next_pipe.x_left, round(next_pipe.gap_top)),
                (next_pipe.x_right, round(next_pipe.gap_bottom)),
                (255, 180, 0),
                1,
            )
        play = det.raw_play
        if play is not None:
            cv2.rectangle(
                img,
                (play.left, play.top),
                (play.left + play.width, play.top + play.height),
                (0, 128, 255),
                2,
            )
            cv2.circle(img, (play.cx, play.cy), 5, (0, 128, 255), -1)

        parts = [reading.state.name]
        if reading.state is GameState.GAME_OVER and reading.play is None:
            parts.append("(PLAY oculto)")
        if bird is not None:
            parts.append(f"y={bird.y:.0f} vy={res.vy:.0f}")
        d = res.decision
        if d is not None:
            ty = round(d.target_y)
            tx = (pipe.x_left + pipe.x_right) // 2 if pipe is not None else w // 2
            cv2.line(img, (x0, ty), (w - 1, ty), (0, 0, 255), 1)
            cv2.circle(img, (tx, ty), 6, (0, 0, 255), 2)
            parts.append(f"line={d.target_y:.0f} {d.reason}")
        cv2.putText(img, " ".join(parts), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(
            img,
            f"g={dyn.g:.0f} dv={dyn.dv:.0f} rise={dyn.rise_px:.0f}",
            (4, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 255, 200),
            1,
        )

        panel = np.zeros_like(img)
        panel[:gt, x0:, 1] = self._brain.perception.pipe_mask
        panel[:gt, x0:x1, 2] = self._brain.perception.bird_mask
        panel[det.y0 : det.y1, :, 0] = det.play_mask
        return np.hstack((img, panel))

    def _shutdown(self, listener: keyboard.Listener | None) -> None:
        with self._timer_lock:
            pending_timers = tuple(self._pending_timers)
            for timer in pending_timers:
                timer.cancel()
        for timer in pending_timers:
            if timer.ident is not None:
                timer.join()
        with self._timer_lock:
            self._pending_timers.clear()
        dyn = self._brain.dynamics
        if self._episode.active:
            idx = len(self._tel.episodes) + 1
            self._tel.episodes.append(self._episode.finish(_ns(), idx, False, dyn.g, dyn.dv))
        self._tel.sync_dynamics(dyn)
        steps: tuple[tuple[str, Callable[[], object]], ...] = (
            ("release_all", self._engine.release_all),
            ("engine.stop", self._engine.stop),
            ("sensor.stop", self._sensor.stop),
            ("listener.stop", listener.stop if listener is not None else (lambda: None)),
            ("destroyAllWindows", cv2.destroyAllWindows if self._debug else (lambda: None)),
        )
        for name, fn in steps:
            try:
                fn()
            except Exception:
                logger.exception("fallo en limpieza: %s", name)


def take_snapshot(cfg: AgentConfig, path: str) -> None:
    sensor = ScreenSensor(cfg.roi, to_gray=False, target_fps=cfg.target_fps)
    sensor.start()
    try:
        if not sensor.wait_for_first_frame(2.0):
            raise RuntimeError(f"sin primer fotograma: {sensor.last_error!r}")
        frame = sensor.get_latest_frame().frame
    finally:
        sensor.stop()
    ok, buf = cv2.imencode(".png", frame)
    if not ok:
        raise RuntimeError("no se pudo codificar el PNG")
    buf.tofile(path)


def _tuplify(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_tuplify(v) for v in value)
    return value


def _load_overrides(path: str) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("el JSON de configuración debe ser un objeto")
    unknown = set(raw) - {f.name for f in fields(AgentConfig)}
    if unknown:
        raise ValueError(f"claves desconocidas en la configuración: {sorted(unknown)}")
    return {k: (v if k == "roi" else _tuplify(v)) for k, v in raw.items()}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Agente autónomo para Flappy Bird (E1)")
    p.add_argument("--debug", action="store_true", help="ventana de depuración en (1000, 200)")
    p.add_argument("--verbose", action="store_true", help="log DEBUG (estimaciones de g y Δv)")
    p.add_argument("--no-dyn", action="store_true", help="desactiva la estimación online de g/Δv")
    p.add_argument("--manual-roi", action="store_true", help="usa el ROI fijo en vez de auto_roi")
    p.add_argument("--episodes", type=int, default=None, help="partidas a jugar (0 = infinito)")
    p.add_argument("--config", default=None, help="JSON con overrides de AgentConfig")
    p.add_argument("--snapshot", default=None, help="guarda un PNG del ROI (tras --delay) y sale")
    p.add_argument("--key", default=None)
    p.add_argument("--cooldown-ms", type=float, default=None)
    p.add_argument("--lookahead-ms", type=float, default=None)
    p.add_argument("--bias-px", type=float, default=None)
    p.add_argument("--ground-top", type=int, default=None)
    p.add_argument("--delay", type=float, default=3.0, help="segundos antes de empezar")
    p.add_argument("--duration", type=float, default=None, help="detener tras N segundos")
    p.add_argument(
        "--inject-delay-ms",
        type=float,
        default=0.0,
        help="demora artificial de taps en milisegundos (0 = desactivada)",
    )
    p.add_argument("--csv-out", default=None, help="exporta episodios y telemetría a CSV")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if not math.isfinite(args.inject_delay_ms) or args.inject_delay_ms < 0:
        p.error("--inject-delay-ms debe ser finito y >= 0")

    if args.delay > 0:
        print(f"Enfoca la ventana del juego en {args.delay:.1f}s...")
        time.sleep(args.delay)

    try:
        overrides: dict[str, Any] = {}
        if not args.manual_roi and not args.config:
            roi, mode = detect_game_roi_auto()
            overrides.update(scale_flappy_params(roi))
            logger.info("Auto-ROI (%s): %s", mode, roi)

        if args.config:
            overrides.update(_load_overrides(args.config))

        cli: dict[str, Any] = {
            "key": args.key,
            "cooldown_ms": args.cooldown_ms,
            "lookahead_ms": args.lookahead_ms,
            "bias_px": args.bias_px,
            "ground_top": args.ground_top,
            "episodes": args.episodes,
            "dyn_enabled": False if args.no_dyn else None,
        }
        overrides.update({k: v for k, v in cli.items() if v is not None})
        cfg = AgentConfig(**overrides)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        p.error(str(exc))

    if args.snapshot:
        take_snapshot(cfg, args.snapshot)
        print(f"Snapshot guardado -> {args.snapshot}")
        return 0

    agent = FlappyAgent(cfg, debug_view=args.debug, inject_delay_ms=args.inject_delay_ms)
    telemetry = agent.run(args.duration, start_delay_s=0.0)
    if args.csv_out:
        telemetry.write_csv(args.csv_out, args.inject_delay_ms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
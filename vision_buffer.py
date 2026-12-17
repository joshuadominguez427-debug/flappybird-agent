from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from types import TracebackType
from typing import Final, Mapping

import cv2
import mss
import mss.exception
import numpy as np
import numpy.typing as npt

logger: Final = logging.getLogger(__name__)

Frame = npt.NDArray[np.uint8]

_REQUIRED_KEYS: Final[tuple[str, ...]] = ("top", "left", "width", "height")
_CAPTURE_ERRORS: Final[tuple[type[BaseException], ...]] = (
    mss.exception.ScreenShotError,
    cv2.error,
    ValueError,
    OSError,
)


class FrameUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ObservationFrame:
    frame: Frame
    timestamp: float
    frame_id: int

    @property
    def age_ms(self) -> float:
        return (time.perf_counter() - self.timestamp) * 1000.0


class ScreenSensor:
    def __init__(
        self,
        monitor: Mapping[str, int],
        to_gray: bool = True,
        target_fps: float = 60.0,
        max_consecutive_errors: int = 50,
    ) -> None:
        missing = [k for k in _REQUIRED_KEYS if k not in monitor]
        if missing:
            raise ValueError(f"monitor sin claves requeridas: {missing}")
        if monitor["width"] <= 0 or monitor["height"] <= 0:
            raise ValueError("monitor['width'] y monitor['height'] deben ser > 0")
        if max_consecutive_errors < 1:
            raise ValueError("max_consecutive_errors debe ser >= 1")

        self._monitor: dict[str, int] = {k: int(monitor[k]) for k in _REQUIRED_KEYS}
        self._to_gray: Final[bool] = to_gray
        self._cvt_code: Final[int] = (
            cv2.COLOR_BGRA2GRAY if to_gray else cv2.COLOR_BGRA2BGR
        )
        self._period: Final[float] = 1.0 / target_fps if target_fps > 0 else 0.0
        self._max_errors: Final[int] = max_consecutive_errors

        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._latest: ObservationFrame | None = None
        self._first_frame = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_error: BaseException | None = None
        self._next_id = 0

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def last_error(self) -> BaseException | None:
        return self._last_error

    def start(self) -> None:
        with self._lifecycle_lock:
            if self.is_running:
                return
            with self._lock:
                self._latest = None
            self._last_error = None
            self._first_frame.clear()
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run, name="ScreenSensor", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> bool:
        with self._lifecycle_lock:
            thread = self._thread
            if thread is None:
                return True
            self._stop_event.set()
            if thread is not threading.current_thread():
                thread.join(timeout)
            if thread.is_alive():
                logger.warning("ScreenSensor no terminó en %.2fs", timeout)
                return False
            self._thread = None
            return True

    def wait_for_first_frame(self, timeout: float | None = None) -> bool:
        return self._first_frame.wait(timeout)

    def get_latest_frame(self) -> ObservationFrame:
        with self._lock:
            obs = self._latest
        if obs is None:
            raise FrameUnavailableError(
                "aún no hay fotogramas"
                if self.is_running
                else "el sensor no está activo o falló"
            ) from self._last_error
        return obs

    @staticmethod
    def is_frame_stale(frame: ObservationFrame, max_age_ms: float = 200.0) -> bool:
        return (time.perf_counter() - frame.timestamp) * 1000.0 > max_age_ms

    def __enter__(self) -> ScreenSensor:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    def _convert(self, shot: mss.screenshot.ScreenShot) -> Frame:
        bgra = np.frombuffer(shot.raw, dtype=np.uint8).reshape(
            shot.height, shot.width, 4
        )
        out: Frame = cv2.cvtColor(bgra, self._cvt_code)
        out.setflags(write=False)
        return out

    def _publish(self, obs: ObservationFrame) -> None:
        with self._lock:
            self._latest = obs
        if not self._first_frame.is_set():
            self._first_frame.set()

    def _run(self) -> None:
        stop = self._stop_event
        period = self._period
        errors = 0
        try:
            with mss.mss() as sct:
                next_tick = time.perf_counter()
                while not stop.is_set():
                    try:
                        shot = sct.grab(self._monitor)
                        ts = time.perf_counter()
                        img = self._convert(shot)
                    except _CAPTURE_ERRORS as exc:
                        errors += 1
                        self._last_error = exc
                        if errors >= self._max_errors:
                            logger.error("captura abortada tras %d errores: %r", errors, exc)
                            break
                        stop.wait(0.005 * min(errors, 20))
                        next_tick = time.perf_counter()
                        continue

                    errors = 0
                    self._next_id += 1
                    self._publish(ObservationFrame(img, ts, self._next_id))

                    if period > 0.0:
                        next_tick += period
                        delay = next_tick - time.perf_counter()
                        if delay > 0.0:
                            time.sleep(delay)
                        else:
                            next_tick = time.perf_counter()
        except Exception as exc:
            self._last_error = exc
            logger.exception("fallo fatal en el hilo de captura")


def _benchmark(duration_s: float = 5.0) -> None:
    roi = {"top": 0, "left": 0, "width": 640, "height": 480}
    with ScreenSensor(roi, to_gray=True, target_fps=60.0) as sensor:
        if not sensor.wait_for_first_frame(2.0):
            raise SystemExit(f"sin primer fotograma: {sensor.last_error!r}")

        read_us: list[float] = []
        ages_ms: list[float] = []
        ids: set[int] = set()
        stale = 0
        t_start = time.perf_counter()
        while time.perf_counter() - t_start < duration_s:
            t0 = time.perf_counter_ns()
            obs = sensor.get_latest_frame()
            read_us.append((time.perf_counter_ns() - t0) / 1000.0)
            ages_ms.append(obs.age_ms)
            ids.add(obs.frame_id)
            stale += sensor.is_frame_stale(obs)
            time.sleep(0.001)
        elapsed = time.perf_counter() - t_start

    r = np.asarray(read_us)
    a = np.asarray(ages_ms)
    print(f"frame shape      : {obs.frame.shape}")
    print(f"capture FPS      : {len(ids) / elapsed:.1f}")
    print(f"lectura (us)     : p50={np.percentile(r, 50):.2f} p99={np.percentile(r, 99):.2f} max={r.max():.2f}")
    print(f"edad frame (ms)  : p50={np.percentile(a, 50):.2f} p99={np.percentile(a, 99):.2f} max={a.max():.2f}")
    print(f"lecturas stale   : {stale}/{len(read_us)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _benchmark()

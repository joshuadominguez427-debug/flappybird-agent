from __future__ import annotations

import atexit
import heapq
import itertools
import logging
import math
import sys
import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass
from types import TracebackType
from typing import Final, Literal, TypeAlias, Union

from pynput import keyboard, mouse

logger: Final = logging.getLogger(__name__)

_NS_PER_MS: Final = 1_000_000
_MAX_RELEASE_RETRIES: Final = 5
_RETRY_DELAY_NS: Final = 2 * _NS_PER_MS

_Target: TypeAlias = Union[keyboard.Key, keyboard.KeyCode, mouse.Button]

_MOUSE_BUTTONS: Final[dict[str, mouse.Button]] = {
    "mouse_left": mouse.Button.left,
    "mouse_right": mouse.Button.right,
    "mouse_middle": mouse.Button.middle,
}

_perf_ns = time.perf_counter_ns


class ActionEngineError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ActionRecord:
    action_id: int
    key: str
    kind: Literal["press", "tap"]
    requested_hold_ms: float
    dispatch_latency_us: float
    hold_error_us: float


@dataclass(slots=True)
class _Event:
    kind: Literal["down", "tap", "up"]
    key: str
    action_id: int
    enqueue_ns: int
    hold_ns: int = 0
    token: int = 0
    attempt: int = 0


@dataclass(slots=True)
class _Held:
    down_ns: int
    release_at_ns: int
    token: int
    action_id: int
    latency_ns: int
    kind: Literal["press", "tap"]


_HeapEntry: TypeAlias = tuple[int, int, _Event]


def _set_timer_resolution(begin: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        winmm = ctypes.windll.winmm
        (winmm.timeBeginPeriod if begin else winmm.timeEndPeriod)(1)
    except (OSError, AttributeError):
        logger.debug("no se pudo ajustar la resolución del temporizador")


def _parse_target(name: str) -> _Target:
    button = _MOUSE_BUTTONS.get(name)
    if button is not None:
        return button
    if len(name) == 1:
        return keyboard.KeyCode.from_char(name)
    member = keyboard.Key.__members__.get(name)
    if member is None:
        raise ValueError(f"tecla desconocida: {name!r}")
    return member


class ActionEngine:
    def __init__(
        self,
        max_hold_ms: float = 5000.0,
        tap_hold_ms: float = 0.0,
        max_pending: int = 256,
        spin_margin_ms: float = 2.0,
        high_res_timer: bool = True,
    ) -> None:
        if max_hold_ms <= 0 or tap_hold_ms < 0 or max_pending < 1 or spin_margin_ms < 0:
            raise ValueError("parámetros de configuración inválidos")

        self._max_hold_ms: Final = max_hold_ms
        self._tap_hold_ns: Final = int(tap_hold_ms * _NS_PER_MS)
        self._max_pending: Final = max_pending
        self._spin_margin_ns: Final = int(spin_margin_ms * _NS_PER_MS)
        self._high_res_timer: Final = high_res_timer

        self._kb = keyboard.Controller()
        self._mouse = mouse.Controller()
        self._targets: dict[str, _Target] = {}

        self._cv = threading.Condition(threading.Lock())
        self._lifecycle = threading.Lock()
        self._heap: list[_HeapEntry] = []
        self._held: dict[str, _Held] = {}
        self._records: deque[ActionRecord] = deque(maxlen=4096)
        self._seq = itertools.count()
        self._ids = itertools.count(1)
        self._tokens = itertools.count(1)

        self._thread: threading.Thread | None = None
        self._running = False
        self._closing = False
        self._halted = False
        self._timer_active = False

        ref = weakref.ref(self)

        def _cleanup() -> None:
            engine = ref()
            if engine is not None:
                engine.release_all()

        atexit.register(_cleanup)

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return self._running and thread is not None and thread.is_alive()

    def start(self) -> None:
        with self._lifecycle:
            if self.is_running:
                return
            if self._high_res_timer:
                _set_timer_resolution(True)
                self._timer_active = True
            with self._cv:
                self._closing = False
                self._halted = False
                self._running = True
            self._thread = threading.Thread(
                target=self._run, name="ActionEngine", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> bool:
        with self._lifecycle:
            thread = self._thread
            if thread is None:
                return True
            with self._cv:
                self._running = False
                self._closing = True
                self._cv.notify_all()
            thread.join(timeout)
            self.release_all()
            if thread.is_alive():
                logger.warning("ActionEngine no terminó en %.2fs", timeout)
                return False
            self._thread = None
            if self._timer_active:
                _set_timer_resolution(False)
                self._timer_active = False
            return True

    def press_key(self, key: str, duration_ms: float = 50.0) -> int:
        if not math.isfinite(duration_ms) or not 0.0 < duration_ms <= self._max_hold_ms:
            raise ValueError(
                f"duration_ms debe estar en (0, {self._max_hold_ms}]: {duration_ms!r}"
            )
        return self._submit("down", key, int(duration_ms * _NS_PER_MS))

    def tap_key(self, key: str) -> int:
        if self._tap_hold_ns > 0:
            return self._submit("down", key, self._tap_hold_ns)
        return self._submit("tap", key, 0)

    def release_all(self) -> int:
        with self._cv:
            self._heap.clear()
            released = self._release_held_locked()
            self._cv.notify()
        return released

    def emergency_stop(self) -> int:
        with self._cv:
            self._halted = True
            self._heap.clear()
            released = self._release_held_locked()
            self._cv.notify()
        return released

    def resume(self) -> None:
        with self._cv:
            self._halted = False

    def held_keys(self) -> frozenset[str]:
        with self._cv:
            return frozenset(self._held)

    def pending_count(self) -> int:
        with self._cv:
            return len(self._heap)

    def pop_records(self) -> list[ActionRecord]:
        with self._cv:
            out = list(self._records)
            self._records.clear()
        return out

    def __enter__(self) -> ActionEngine:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    def _resolve(self, key: str) -> str:
        name = key.strip().lower()
        if name not in self._targets:
            self._targets[name] = _parse_target(name)
        return name

    def _submit(self, kind: Literal["down", "tap"], key: str, hold_ns: int) -> int:
        name = self._resolve(key)
        now = _perf_ns()
        with self._cv:
            if not self._running:
                raise ActionEngineError("el motor no está en ejecución")
            if self._halted:
                raise ActionEngineError("emergency_stop activo; llama a resume()")
            if len(self._heap) >= self._max_pending:
                raise ActionEngineError("cola de acciones llena")
            action_id = next(self._ids)
            self._schedule(now, _Event(kind, name, action_id, now, hold_ns))
            self._cv.notify()
        return action_id

    def _schedule(self, deadline_ns: int, event: _Event) -> None:
        heapq.heappush(self._heap, (deadline_ns, next(self._seq), event))

    def _send(self, name: str, down: bool) -> None:
        target = self._targets[name]
        if isinstance(target, mouse.Button):
            (self._mouse.press if down else self._mouse.release)(target)
        else:
            (self._kb.press if down else self._kb.release)(target)

    def _release_held_locked(self) -> int:
        released = 0
        for name in list(self._held):
            for _ in range(3):
                try:
                    self._send(name, False)
                except Exception:
                    logger.exception("fallo liberando %r", name)
                else:
                    del self._held[name]
                    released += 1
                    break
        if self._held:
            logger.critical("teclas que no se pudieron liberar: %s", sorted(self._held))
        return released

    def _run(self) -> None:
        cv = self._cv
        heap = self._heap
        margin = self._spin_margin_ns
        try:
            while True:
                with cv:
                    while True:
                        if self._closing:
                            return
                        if not heap:
                            cv.wait()
                            continue
                        remaining = heap[0][0] - _perf_ns()
                        if remaining > margin:
                            cv.wait((remaining - margin) / 1e9)
                            continue
                        entry = heap[0]
                        break

                deadline = entry[0]
                while _perf_ns() < deadline:
                    time.sleep(0)

                with cv:
                    if self._closing:
                        return
                    if not heap or heap[0] is not entry:
                        continue
                    heapq.heappop(heap)
                    self._execute(entry[2])
        except Exception:
            logger.exception("fallo fatal en el hilo del motor de acciones")
        finally:
            with self._cv:
                self._running = False
                self._heap.clear()
                self._release_held_locked()

    def _execute(self, event: _Event) -> None:
        try:
            if event.kind == "up":
                self._do_up(event)
            elif event.kind == "down":
                self._do_down(event)
            else:
                self._do_tap(event)
        except Exception:
            logger.exception("fallo ejecutando %s %r", event.kind, event.key)

    def _do_down(self, ev: _Event) -> None:
        held = self._held.get(ev.key)
        t0 = _perf_ns()
        if held is None:
            try:
                self._send(ev.key, True)
            except Exception:
                try:
                    self._send(ev.key, False)
                except Exception:
                    pass
                raise
            t1 = _perf_ns()
            token = next(self._tokens)
            release_at = t1 + ev.hold_ns
            self._held[ev.key] = _Held(
                t1, release_at, token, ev.action_id, t0 - ev.enqueue_ns, "press"
            )
            self._schedule(release_at, _Event("up", ev.key, ev.action_id, t1, token=token))
            return
        release_at = t0 + ev.hold_ns
        if release_at > held.release_at_ns:
            held.release_at_ns = release_at
            held.token = next(self._tokens)
            self._schedule(
                release_at, _Event("up", ev.key, held.action_id, t0, token=held.token)
            )

    def _do_tap(self, ev: _Event) -> None:
        if ev.key in self._held:
            return
        t0 = _perf_ns()
        self._send(ev.key, True)
        t1 = _perf_ns()
        try:
            self._send(ev.key, False)
        except Exception:
            token = next(self._tokens)
            self._held[ev.key] = _Held(t1, t1, token, ev.action_id, t0 - ev.enqueue_ns, "tap")
            self._schedule(
                t1 + _RETRY_DELAY_NS,
                _Event("up", ev.key, ev.action_id, t1, token=token, attempt=1),
            )
            raise
        t2 = _perf_ns()
        self._records.append(
            ActionRecord(
                ev.action_id,
                ev.key,
                "tap",
                0.0,
                (t0 - ev.enqueue_ns) / 1000.0,
                (t2 - t1) / 1000.0,
            )
        )

    def _do_up(self, ev: _Event) -> None:
        held = self._held.get(ev.key)
        if held is None or held.token != ev.token:
            return
        try:
            self._send(ev.key, False)
        except Exception:
            if ev.attempt >= _MAX_RELEASE_RETRIES:
                logger.critical("no se pudo liberar %r tras %d intentos", ev.key, ev.attempt)
                return
            logger.warning("reintentando liberar %r", ev.key)
            ev.attempt += 1
            self._schedule(_perf_ns() + _RETRY_DELAY_NS, ev)
            return
        t = _perf_ns()
        del self._held[ev.key]
        expected = held.release_at_ns - held.down_ns
        self._records.append(
            ActionRecord(
                held.action_id,
                ev.key,
                held.kind,
                expected / _NS_PER_MS,
                held.latency_ns / 1000.0,
                ((t - held.down_ns) - expected) / 1000.0,
            )
        )


def _pct(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * p / 100.0))]


def _report(label: str, values: list[float], unit: str) -> None:
    if not values:
        print(f"{label:<26}: sin datos")
        return
    print(
        f"{label:<26}: p50={_pct(values, 50):9.1f} p99={_pct(values, 99):9.1f} "
        f"max={max(values):9.1f} {unit}"
    )


def _wait_records(engine: ActionEngine, count: int, timeout_s: float) -> list[ActionRecord]:
    out: list[ActionRecord] = []
    end = time.perf_counter() + timeout_s
    while len(out) < count and time.perf_counter() < end:
        out.extend(engine.pop_records())
        time.sleep(0.005)
    return out


def _benchmark(key: str, countdown_s: float = 3.0) -> None:
    print(f"Se enviarán pulsaciones REALES de {key!r} a la ventana activa.")
    time.sleep(countdown_s)

    with ActionEngine() as engine:
        enqueue_us: list[float] = []
        n = 60
        for _ in range(n):
            t0 = time.perf_counter_ns()
            engine.press_key(key, 50.0)
            enqueue_us.append((time.perf_counter_ns() - t0) / 1000.0)
            time.sleep(0.07)
        recs = _wait_records(engine, n, 1.0)
        _report("encolado press (caller)", enqueue_us, "us")
        _report("latencia de despacho", [r.dispatch_latency_us for r in recs], "us")
        _report("error de duración 50ms", [r.hold_error_us for r in recs], "us")

        burst = 100
        t0 = time.perf_counter()
        for _ in range(burst):
            engine.tap_key(key)
        enqueue_total_ms = (time.perf_counter() - t0) * 1000.0
        recs = _wait_records(engine, burst, 2.0)
        drain_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"ráfaga {burst} taps          : encolado={enqueue_total_ms:.2f} ms "
            f"drenado={drain_ms:.2f} ms ejecutados={len(recs)}"
        )

        def spam() -> None:
            for _ in range(40):
                engine.press_key(key, 20.0)
                time.sleep(0.003)

        threads = [threading.Thread(target=spam) for _ in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        time.sleep(0.3)
        engine.pop_records()
        ok = not engine.held_keys() and engine.pending_count() == 0
        print(f"concurrencia 4 hilos       : {'PASS' if ok else 'FAIL'}")

        engine.press_key(key, 3000.0)
        time.sleep(0.05)
        t0 = time.perf_counter_ns()
        engine.release_all()
        release_us = (time.perf_counter_ns() - t0) / 1000.0
        ok = not engine.held_keys() and engine.pending_count() == 0
        print(f"release_all                : {'PASS' if ok else 'FAIL'} ({release_us:.1f} us)")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _benchmark(sys.argv[1] if len(sys.argv) > 1 else "f13")

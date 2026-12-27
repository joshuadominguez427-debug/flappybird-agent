import csv
import tempfile
import threading
import time
import unittest
from pathlib import Path

from flappy_agent import AgentConfig, EpisodeRecord, FlappyAgent, Telemetry


class FakeEngine:
    def __init__(self) -> None:
        self.dispatched = threading.Event()
        self.keys: list[str] = []

    def tap_key(self, key: str) -> None:
        self.keys.append(key)
        self.dispatched.set()

    def release_all(self) -> None:
        pass

    def stop(self) -> None:
        pass


class FakeSensor:
    def stop(self) -> None:
        pass


class TelemetryCsvTests(unittest.TestCase):
    def test_exports_episode_and_telemetry_columns(self) -> None:
        telemetry = Telemetry()
        telemetry.first_ns = 1_000_000_000
        telemetry.last_ns = 2_000_000_000
        telemetry.cycle_ns = [10_000_000, 20_000_000]
        telemetry.perception_ns = [4_000_000, 8_000_000]
        telemetry.age_ms = [3.0, 5.0]
        telemetry.dropped = 2
        telemetry.stale = 1
        telemetry.play_hidden = 4
        telemetry.action_errors = 1
        telemetry.episodes = [EpisodeRecord(1, 12.5, 3, 7, True, 1300.0, 360.0)]

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "telemetry.csv"
            telemetry.write_csv(str(path), 80.0)

            with path.open(encoding="utf-8", newline="") as csv_file:
                rows = list(csv.DictReader(csv_file))

        self.assertEqual(len(rows), 1)
        self.assertEqual(
            list(rows[0]),
            [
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
            ],
        )
        self.assertEqual(rows[0]["run_delay_ms"], "80.0")
        self.assertEqual(rows[0]["episode"], "1")
        self.assertEqual(rows[0]["completed"], "True")
        self.assertEqual(rows[0]["taps"], "7")
        self.assertEqual(rows[0]["dropped"], "2")
        self.assertEqual(rows[0]["action_errors"], "1")

    def test_exports_run_row_when_no_episode_was_started(self) -> None:
        telemetry = Telemetry()

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "telemetry.csv"
            telemetry.write_csv(str(path), 0.0)
            with path.open(encoding="utf-8", newline="") as csv_file:
                rows = list(csv.DictReader(csv_file))

        self.assertEqual(rows[0]["episode"], "0")
        self.assertEqual(rows[0]["completed"], "False")


class DelayedTapTests(unittest.TestCase):
    def test_timer_dispatches_without_blocking_and_shutdown_cancels_pending_timers(self) -> None:
        engine = FakeEngine()
        agent = FlappyAgent(
            AgentConfig(roi={"top": 172, "left": 112, "width": 336, "height": 600}),
            sensor=FakeSensor(),  # type: ignore[arg-type]
            engine=engine,  # type: ignore[arg-type]
            mouse_ctl=object(),  # type: ignore[arg-type]
            inject_delay_ms=300,
        )

        started = time.perf_counter()
        agent._schedule_delayed_tap("space")
        elapsed = time.perf_counter() - started

        self.assertLess(elapsed, 0.15)
        self.assertFalse(engine.dispatched.wait(0.05))
        self.assertTrue(engine.dispatched.wait(1.0))
        self.assertEqual(engine.keys, ["space"])

        pending_engine = FakeEngine()
        pending_agent = FlappyAgent(
            AgentConfig(roi={"top": 172, "left": 112, "width": 336, "height": 600}),
            sensor=FakeSensor(),  # type: ignore[arg-type]
            engine=pending_engine,  # type: ignore[arg-type]
            mouse_ctl=object(),  # type: ignore[arg-type]
            inject_delay_ms=1000,
        )
        pending_agent._schedule_delayed_tap("space")
        pending_agent._shutdown(None)
        self.assertFalse(pending_engine.dispatched.wait(0.05))


if __name__ == "__main__":
    unittest.main()

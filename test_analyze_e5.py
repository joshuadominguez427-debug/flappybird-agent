import csv
import tempfile
import unittest
from pathlib import Path

from analyze_e5 import half_score_delay, plot_latency_curve, read_episodes, summarize


FIELDS = (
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


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def row(delay: int, episode: int, score: int, duration: float, completed: bool = True) -> dict[str, object]:
    return {
        "run_delay_ms": delay,
        "episode": episode,
        "completed": completed,
        "duration_s": duration,
        "score_est": score,
        "taps": 5,
        "g_hat": 1300,
        "dv_hat": 360,
        "fps_eff": 60,
        "cycle_p50_ms": 10,
        "cycle_p99_ms": 20,
        "perc_p50_ms": 3,
        "perc_p99_ms": 6,
        "age_p50_ms": 4,
        "age_p99_ms": 8,
        "dropped": 0,
        "stale": 0,
        "play_hidden": 0,
        "action_errors": 0,
    }


class AnalyzeE5Tests(unittest.TestCase):
    def test_loads_all_runs_and_computes_half_score_delay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_csv(folder / "e1_nominal.csv", [row(0, 1, 10, 20), row(0, 2, 14, 24)])
            write_csv(folder / "e5_100ms.csv", [row(100, 1, 8, 18)])
            write_csv(
                folder / "e5_400ms.csv",
                [row(400, 1, 4, 10), row(400, 2, 4, 14), row(400, 3, 0, 8, False)],
            )
            write_csv(folder / "ignored.csv", [row(900, 1, 0, 2)])

            episodes = read_episodes(folder)
            summaries = summarize(episodes)
            crossing = half_score_delay(summaries)

        self.assertEqual(len(episodes), 5)
        nominal = summaries[0]
        self.assertEqual(nominal.run_delay_ms, 0)
        self.assertEqual(nominal.score_mean, 12)
        self.assertAlmostEqual(nominal.score_std, 2.828427, places=5)
        self.assertAlmostEqual(crossing or 0, 250)

    def test_generates_log_scale_latency_curve_with_band(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_csv(folder / "e1_nominal.csv", [row(0, 1, 10, 20)])
            write_csv(folder / "e5_100ms.csv", [row(100, 1, 8, 18)])
            write_csv(folder / "e5_400ms.csv", [row(400, 1, 4, 10)])
            summaries = summarize(read_episodes(folder))
            output = folder / "e5_latency_curve.png"

            plot_latency_curve(summaries, output, half_score_delay(summaries))

            self.assertGreater(output.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()

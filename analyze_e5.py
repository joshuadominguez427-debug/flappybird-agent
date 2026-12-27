from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS = (
    "score_est",
    "duration_s",
    "fps_eff",
    "cycle_p50_ms",
    "cycle_p99_ms",
)
REQUIRED_COLUMNS = {"run_delay_ms", "completed", *METRICS}
NOMINAL_FILE = "e1_nominal.csv"
LATENCY_GLOB = "e5_*ms.csv"
HALF_SCORE_FRACTION = 0.5
LATENCY_BAND_MS = (200.0, 500.0)


@dataclass(frozen=True)
class Episode:
    source: str
    run_delay_ms: float
    score_est: float
    duration_s: float
    fps_eff: float
    cycle_p50_ms: float
    cycle_p99_ms: float


@dataclass(frozen=True)
class Summary:
    run_delay_ms: float
    count: int
    score_mean: float
    score_std: float
    duration_mean: float
    duration_std: float
    fps_eff: float
    cycle_p50_ms: float
    cycle_p99_ms: float


def _parse_float(value: str, column: str, source: Path, line: int) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{source}:{line}: valor inválido para {column}: {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{source}:{line}: {column} debe ser finito")
    return parsed


def read_episodes(input_dir: Path) -> list[Episode]:
    nominal_path = input_dir / NOMINAL_FILE
    paths = sorted({nominal_path, *input_dir.glob(LATENCY_GLOB)})
    if not nominal_path.is_file():
        raise FileNotFoundError(f"no se encontró el CSV nominal requerido: {nominal_path}")
    if not any(path.is_file() and path != nominal_path for path in paths):
        raise FileNotFoundError(f"no se encontraron archivos {LATENCY_GLOB} en {input_dir}")

    episodes: list[Episode] = []
    for path in paths:
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            missing = REQUIRED_COLUMNS - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{path}: faltan columnas: {', '.join(sorted(missing))}")
            for line, row in enumerate(reader, start=2):
                completed = (row["completed"] or "").strip().casefold()
                if completed not in {"true", "false"}:
                    raise ValueError(f"{path}:{line}: completed debe ser True o False")
                if completed == "false":
                    continue
                values = {
                    column: _parse_float(row[column] or "", column, path, line)
                    for column in ("run_delay_ms", *METRICS)
                }
                if values["run_delay_ms"] < 0:
                    raise ValueError(f"{path}:{line}: run_delay_ms no puede ser negativo")
                episodes.append(Episode(path.name, **values))

    if not episodes:
        raise ValueError("no hay episodios completos para analizar")
    if not any(episode.source == NOMINAL_FILE and episode.run_delay_ms == 0 for episode in episodes):
        raise ValueError(f"{nominal_path}: se requiere al menos un episodio completo con demora 0 ms")
    return episodes


def summarize(episodes: Iterable[Episode]) -> list[Summary]:
    grouped: dict[float, list[Episode]] = defaultdict(list)
    for episode in episodes:
        grouped[episode.run_delay_ms].append(episode)

    result: list[Summary] = []
    for delay, rows in sorted(grouped.items()):
        scores = [row.score_est for row in rows]
        durations = [row.duration_s for row in rows]
        result.append(
            Summary(
                run_delay_ms=delay,
                count=len(rows),
                score_mean=statistics.mean(scores),
                score_std=statistics.stdev(scores) if len(scores) > 1 else 0.0,
                duration_mean=statistics.mean(durations),
                duration_std=statistics.stdev(durations) if len(durations) > 1 else 0.0,
                fps_eff=statistics.mean(row.fps_eff for row in rows),
                cycle_p50_ms=statistics.mean(row.cycle_p50_ms for row in rows),
                cycle_p99_ms=statistics.mean(row.cycle_p99_ms for row in rows),
            )
        )
    return result


def half_score_delay(summaries: list[Summary]) -> float | None:
    by_delay = {summary.run_delay_ms: summary for summary in summaries}
    nominal = by_delay.get(0.0)
    if nominal is None:
        return None
    threshold = nominal.score_mean * HALF_SCORE_FRACTION
    previous_delay = 0.0
    previous_score = nominal.score_mean
    for summary in sorted((s for s in summaries if s.run_delay_ms > 0), key=lambda s: s.run_delay_ms):
        score = summary.score_mean
        if score <= threshold:
            if previous_score == threshold:
                return previous_delay
            if previous_score == score:
                return summary.run_delay_ms
            fraction = (previous_score - threshold) / (previous_score - score)
            return previous_delay + fraction * (summary.run_delay_ms - previous_delay)
        previous_delay, previous_score = summary.run_delay_ms, score
    return None


def print_summary(summaries: list[Summary], crossing_ms: float | None) -> None:
    print(
        "run_delay_ms,n,score_mean,score_std,duration_s_mean,duration_s_std,"
        "fps_eff,cycle_p50_ms,cycle_p99_ms"
    )
    for summary in summaries:
        print(
            f"{summary.run_delay_ms:g},{summary.count},"
            f"{summary.score_mean:.3f},{summary.score_std:.3f},"
            f"{summary.duration_mean:.3f},{summary.duration_std:.3f},"
            f"{summary.fps_eff:.3f},{summary.cycle_p50_ms:.3f},{summary.cycle_p99_ms:.3f}"
        )
    if crossing_ms is None:
        print("Retardo al 50% del puntaje nominal: no observado en los niveles medidos.")
    else:
        print(f"Retardo estimado al 50% del puntaje nominal: {crossing_ms:.1f} ms.")


def plot_latency_curve(
    summaries: list[Summary], output_path: Path, crossing_ms: float | None
) -> None:
    nominal = next(summary for summary in summaries if summary.run_delay_ms == 0)
    measured = sorted(
        (summary for summary in summaries if summary.run_delay_ms > 0),
        key=lambda summary: summary.run_delay_ms,
    )
    if not measured:
        raise ValueError("se requiere al menos un nivel de retardo positivo para graficar")

    delays = [summary.run_delay_ms for summary in measured]
    scores = [summary.score_mean for summary in measured]
    score_std = [summary.score_std for summary in measured]
    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.axvspan(*LATENCY_BAND_MS, color="orange", alpha=0.18, label="Banda 200–500 ms")
    axis.plot(delays, scores, color="#1769aa", marker="o", label="Puntaje medio")
    axis.errorbar(delays, scores, yerr=score_std, fmt="none", ecolor="#1769aa", capsize=3)
    axis.axhline(
        nominal.score_mean,
        color="#555555",
        linestyle=":",
        linewidth=1.5,
        label=f"Nominal (0 ms): {nominal.score_mean:.2f}",
    )
    axis.annotate(
        f"Nominal 0 ms: {nominal.score_mean:.2f}",
        xy=(0.01, nominal.score_mean),
        xycoords=("axes fraction", "data"),
        xytext=(5, 5),
        textcoords="offset points",
        color="#555555",
        fontsize=8,
    )
    if crossing_ms is not None and crossing_ms > 0:
        axis.axvline(
            crossing_ms,
            color="#b3261e",
            linestyle="--",
            label=f"50% nominal: {crossing_ms:.1f} ms",
        )

    axis.set_xscale("log")
    axis.set_xlim(min(min(delays), LATENCY_BAND_MS[0]) * 0.8, max(max(delays), LATENCY_BAND_MS[1]) * 1.2)
    axis.set_xlabel("Retardo inyectado (ms, escala logarítmica)")
    axis.set_ylabel("Puntaje medio estimado")
    axis.set_title("Puntaje de Flappy Bird frente al retardo inyectado")
    axis.grid(True, which="both", linestyle=":", alpha=0.45)
    axis.legend()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resume CSV de latencia E5 y genera la grafica de puntaje."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("."),
        help="carpeta con e1_nominal.csv y e5_*ms.csv (predeterminado: carpeta actual)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("e5_latency_curve.png"),
        help="ruta de salida de la gráfica",
    )
    args = parser.parse_args(argv)

    try:
        summaries = summarize(read_episodes(args.input_dir))
        crossing_ms = half_score_delay(summaries)
        print_summary(summaries, crossing_ms)
        plot_latency_curve(summaries, args.output, crossing_ms)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Gráfica guardada en {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

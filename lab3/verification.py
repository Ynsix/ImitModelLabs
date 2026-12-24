"""Верификация по формулам Эрланга C. Запуск: python -m lab3.verification"""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lab3.model import CallCenter, generate_calls
from lab3.stats import erlang_c, interval

RESULTS = Path(__file__).parent / "results"
MU = 0.25  # разговор в среднем 4 минуты
POINTS = {2: 0.75, 3: 0.80, 4: 0.85}  # число операторов: загрузка
REPEATS = 30  # у каждого повторения свой seed: 2001, 2002, ... для N = 2, 3001, ... для N = 3
CALLS, WARMUP = 30_000, 3_000
T = 1.0  # порог ожидания, мин


def waits(point):
    """Ожидания всех вызовов одного прогона в порядке прихода."""
    n, seed = point
    calls = CallCenter(n).run(generate_calls(seed, CALLS, POINTS[n] * n * MU, MU))
    return np.array([call.wait for call in calls])


def verification_table(runs):
    rows = []
    for n, rho in POINTS.items():
        lam = rho * n * MU
        p_wait, theory = erlang_c(lam, MU, n)
        window = [run[WARMUP:] for run in runs[n]]
        model = interval([w.mean() for w in window])
        rows.append(
            {
                "n": n,
                "rho": rho,
                "lam": lam,
                "theory": theory,
                "model": model.center,
                "half": model.half,
                "covered": theory in model,
                "p_wait_theory": p_wait,
                "p_wait_model": float(mean((w > 0).mean() for w in window)),
                "late_theory": p_wait * float(np.exp(-(n * MU - lam) * T)),
                "late_model": float(mean((w > T).mean() for w in window)),
            }
        )
    return rows


def start(seed, n=4):
    """Короткий прогон: первые 2000 вызовов самого загруженного варианта."""
    calls = CallCenter(n).run(generate_calls(seed, 2000, POINTS[n] * n * MU, MU))
    return np.array([call.wait for call in calls])


def causes_table(starts, long_runs, n=4):
    """Что делают с расхождением число повторений, длина прогона и отбрасывание начала."""
    theory = erlang_c(POINTS[n] * n * MU, MU, n)[1]
    cases = [
        ("30 прогонов, вызовы 1–500", [run[:500] for run in starts[:30]]),
        ("1000 прогонов, вызовы 1–500", [run[:500] for run in starts]),
        ("1000 прогонов, вызовы 1501–2000", [run[1500:] for run in starts]),
        ("30 прогонов, вызовы 3001–30 000", [run[WARMUP:] for run in long_runs]),
    ]
    rows = []
    for name, windows in cases:
        model = interval([window.mean() for window in windows])
        shift = 100 * (model.center / theory - 1)
        rows.append(
            {"case": name, "model": model.center, "half": model.half, "shift": shift, "covered": theory in model}
        )
    return rows


def plot_warmup(starts, n=4, window=50):
    """Скользящее среднее ожидания по номеру вызова, усреднённое по 1000 прогонов."""
    smooth = np.convolve(np.mean(starts, axis=0), np.ones(window) / window, "valid")
    plt.figure(figsize=(9, 4))
    plt.plot(np.arange(len(smooth)) + window / 2, smooth, label=f"модель, скользящее среднее по {window} вызовам")
    plt.axhline(erlang_c(POINTS[n] * n * MU, MU, n)[1], color="red", linestyle="--", label="формула Эрланга")
    plt.xlabel("Номер вызова")
    plt.ylabel("Ожидание, мин")
    plt.ylim(0, None)
    plt.xlim(0, 2000)
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(RESULTS / "warmup.png", dpi=150)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    points = [(n, 1000 * n + r) for n, r in product(POINTS, range(1, REPEATS + 1))]
    with ProcessPoolExecutor() as pool:
        done = dict(zip(points, pool.map(waits, points)))
        starts = list(pool.map(start, range(10_001, 11_001), chunksize=20))
    all_runs = {n: [run for (m, _), run in done.items() if m == n] for n in POINTS}
    plot_warmup(starts)
    summary = {"verification": verification_table(all_runs), "causes": causes_table(starts, all_runs[4])}
    text = json.dumps(summary, ensure_ascii=False, indent=1)
    (RESULTS / "verification.json").write_text(text, encoding="utf-8")
    print(text)

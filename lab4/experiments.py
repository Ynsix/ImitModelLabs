"""Все расчёты работы. Запуск: python -m lab4.experiments

План зафиксирован до прогонов: параметры, длина окна и списки seed записаны ниже.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from math import ceil, sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student

from lab3.model import CallCenter, generate_calls
from lab3.stats import erlang_c, interval
from lab4.chain import expected_waits
from lab4.fast import average_curve
from lab4.warmup import WINDOW, changes, cutoff, moving_average

RESULTS = Path(__file__).parent / "results"
N, RHO, MU = 3, 0.80, 0.25  # базовая точка: 3 оператора, разговор в среднем 4 минуты
N0 = 6000  # вызовов в прогоне
VIP_SHARE = 0.2
PRECISION = 0.05  # полуширина интервала не больше 5 % от среднего
SMOOTHING = (500, 100, 20)
CORNERS = {"−−": (2, 0.75), "+−": (4, 0.75), "−+": (2, 0.90), "++": (4, 0.90)}

SEEDS = {
    "welch": range(1, 6),
    "curve": 9001,  # начальное значение для 50 000 прогонов
    "pilot": range(101, 111),
    "main": range(201, 221),
    "series": [range(first, first + 20) for first in (301, 401, 501, 601)],
    "corners": {"−−": range(1101, 1121), "+−": range(1201, 1221), "−+": range(1301, 1321), "++": range(1401, 1421)},
    "common": range(2001, 2016),
    "fifo": range(2101, 2116),
    "priority": range(2201, 2216),
    "ten_fifo": range(2301, 2311),
    "ten_priority": range(2401, 2411),
}


def one_run(job):
    """Один прогон модели из работы № 3: ожидания в порядке прихода и метки VIP."""
    seed, n, rho, vip_share, vip_first, length = job
    calls = CallCenter(n, vip_first).run(generate_calls(seed, length, rho * n * MU, MU, vip_share))
    return np.array([call.wait for call in calls]), np.array([call.vip for call in calls])


@cache
def processes():
    """Один набор процессов на все прогоны: в Windows их запуск занимает заметное время."""
    return ProcessPoolExecutor()


def run(seeds, n=N, rho=RHO, vip_share=0.0, vip_first=True, length=N0):
    jobs = [(seed, n, rho, vip_share, vip_first, length) for seed in seeds]
    return list(processes().map(one_run, jobs))


def response(runs, start, window=WINDOW, usual_only=False):
    """Y каждого прогона: среднее ожидание вызовов start+1 ... start+window по порядку прихода."""
    values = []
    for waits, vip in runs:
        part, marks = waits[start : start + window], vip[start : start + window]
        values.append(float(part[~marks].mean() if usual_only else part.mean()))
    return values


def as_dict(values, theory=None):
    found = interval(values)
    result = {"mean": found.center, "half": found.half, "sd": found.sd, "n": found.n}
    if theory is not None:
        result["covered"] = theory in found
    return result


# Часть 2


def part_2():
    lam = RHO * N * MU
    literal = []
    for length in (N0, 2 * N0, 4 * N0, 8 * N0):
        average = np.mean([waits for waits, _ in run(SEEDS["welch"], length=length)], axis=0)
        if length == N0:
            five = average
        literal.append(
            {
                "length": length,
                "cutoff": {w: cutoff(average, w) for w in SMOOTHING},
                "typical_change": {w: 100 * float(np.median(changes(average, w))) for w in SMOOTHING},
            }
        )

    curves = {
        "simulation": average_curve(SEEDS["curve"], 50_000, N0, N, lam, MU),
        "usual": average_curve(SEEDS["curve"] + 1, 50_000, N0, N, lam, MU, VIP_SHARE),
        "chain": expected_waits(N0, N, lam, MU),
    }
    for corner, (n, rho) in CORNERS.items():
        curves[corner] = expected_waits(N0, n, rho * n * MU, MU)
    cutoffs = {name: {w: cutoff(curve, w) for w in SMOOTHING} for name, curve in curves.items()}
    start = max(cutoffs[name][500] for name in cutoffs)
    plot_welch(five, curves, start)

    chain = curves["chain"]
    without, with_warmup = five[:WINDOW].mean(), five[start : start + WINDOW].mean()
    return start, {
        "literal": literal,
        "cutoffs": cutoffs,
        "L": start,
        "five_runs": {"without": float(without), "with": float(with_warmup)},
        "exact": {
            "without": float(chain[:WINDOW].mean()),
            "with": float(chain[start : start + WINDOW].mean()),
            "without_long": float(chain[: 2 * WINDOW].mean()),
            "with_long": float(chain[start : start + 2 * WINDOW].mean()),
        },
    }


def plot_welch(five, curves, start):
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
    number = np.arange(1, N0 + 1)
    for w, width in zip(reversed(SMOOTHING), (0.6, 1.0, 2.2)):
        left.plot(number, moving_average(five, w), linewidth=width, label=f"w = {w}")
    left.set(title="5 прогонов", xlabel="Номер вызова", ylabel="Ожидание, мин", ylim=(0, None))
    left.legend()
    for name, label in (("simulation", "все вызовы, p = 0"), ("usual", "обычные вызовы, p = 0,2")):
        right.plot(number, moving_average(curves[name], 20), label=label)
    right.axvline(start, color="black", linestyle="--", label=f"L = {start}")
    right.axvspan(start, start + WINDOW, color="green", alpha=0.12, label="окно W = 2000")
    right.set(title="Среднее по 50 000 прогонов", xlabel="Номер вызова", ylim=(0, None))
    right.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(RESULTS / "welch.png", dpi=150)
    plt.close(figure)


# Часть 3


def part_3(start):
    theory = erlang_c(RHO * N * MU, MU, N)[1]
    pilot_runs = run(SEEDS["pilot"])
    pilot = as_dict(response(pilot_runs, start))
    wanted = ceil((1.96 * pilot["sd"] / (PRECISION * pilot["mean"])) ** 2)
    repeats = min(20, max(10, wanted))

    main_runs = run(SEEDS["main"][:repeats])
    series = [as_dict(response(main_runs, start), theory)]
    for seeds in SEEDS["series"]:
        series.append(as_dict(response(run(seeds[:repeats]), start), theory))

    plot_series(series, theory)
    # Один прогон, если соседние ожидания ошибочно считать независимыми
    waits = main_runs[0][0][start : start + WINDOW]
    naive = 1.96 * waits.std(ddof=1) / sqrt(WINDOW)
    return repeats, {
        "theory": theory,
        "pilot": pilot,
        "wanted": wanted,
        "repeats": repeats,
        "series": series,
        "later_start": as_dict(response(main_runs, start * 3 // 2), theory),
        "double_window": as_dict(response(main_runs, start, 2 * WINDOW), theory),
        "sd_1000": as_dict(response(pilot_runs, start, 1000)),
        "naive_half": float(naive),
    }


def plot_series(series, theory):
    plt.figure(figsize=(8, 3.2))
    names = ["основная", *(f"серия {i}" for i in range(2, len(series) + 1))]
    means, halves = [row["mean"] for row in series], [row["half"] for row in series]
    plt.errorbar(means, names, xerr=halves, fmt="o", capsize=5)
    plt.axvline(theory, color="red", linestyle="--", label=f"формула Эрланга, {theory:.2f}".replace(".", ","))
    plt.gca().invert_yaxis()
    plt.xlabel("Среднее ожидание и 95 %-й интервал, мин")
    plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout()
    plt.savefig(RESULTS / "series.png", dpi=150)
    plt.close()


# Часть 4


def part_4(start, repeats):
    table = {}
    for corner, (n, rho) in CORNERS.items():
        values = response(run(SEEDS["corners"][corner][:repeats], n, rho), start)
        lam = rho * n * MU
        table[corner] = {"operators": n, "rho": rho, "lam": lam, "theory": erlang_c(lam, MU, n)[1], **as_dict(values)}

    signs = {"A": (-1, 1, -1, 1), "B": (-1, -1, 1, 1), "AB": (1, -1, -1, 1)}
    pooled = sqrt(np.mean([row["sd"] ** 2 for row in table.values()]))
    quantile = student_quantile(4 * (repeats - 1))
    # Поправка Уэлча — Саттертуэйта: дисперсии углов разные, честных степеней свободы меньше
    squares = [row["sd"] ** 2 for row in table.values()]
    degrees = sum(squares) ** 2 / sum(square**2 / (repeats - 1) for square in squares)
    corrected = student_quantile(degrees) * pooled / sqrt(repeats)
    effects = {}
    for name, sign in signs.items():
        effects[name] = {
            "effect": float(sum(s * row["mean"] for s, row in zip(sign, table.values())) / 2),
            "half": quantile * pooled / sqrt(repeats),
            "theory": sum(s * row["theory"] for s, row in zip(sign, table.values())) / 2,
        }

    # Та же проверка только по самым шумным углам, с их собственными дисперсиями
    def difference(high, low):
        a, b = table[high], table[low]
        half = student_quantile(repeats - 1) * sqrt((a["sd"] ** 2 + b["sd"] ** 2) / repeats)
        return {"difference": a["mean"] - b["mean"], "half": half}

    heavy = {
        "A при ρ = 0,90": difference("++", "−+"),
        "A при ρ = 0,75": difference("+−", "−−"),
        "B при N = 2": difference("−+", "−−"),
        "B при N = 4": difference("++", "+−"),
    }
    return {
        "corners": table,
        "effects": effects,
        "pooled_sd": pooled,
        "corrected_degrees": degrees,
        "corrected_half": corrected,
        "heavy": heavy,
    }


def student_quantile(degrees):
    return float(student.ppf(0.975, degrees))


# Часть 5


def part_5(start, repeats):
    pairs = min(repeats, 15)

    def policy(seeds, vip_first):
        return run(seeds, vip_share=VIP_SHARE, vip_first=vip_first)

    def usual(runs, first=start):
        return response(runs, first, usual_only=True)

    def subtract(a, b):
        return [x - y for x, y in zip(a, b)]

    fifo, priority = policy(SEEDS["common"][:pairs], False), policy(SEEDS["common"][:pairs], True)
    other_fifo, other_priority = policy(SEEDS["fifo"][:pairs], False), policy(SEEDS["priority"][:pairs], True)
    honest = as_dict(subtract(usual(priority), usual(fifo)))

    ten = []
    for one_fifo, one_priority in zip(policy(SEEDS["ten_fifo"], False), policy(SEEDS["ten_priority"], True)):
        samples = [w[start : start + WINDOW][~v[start : start + WINDOW]] for w, v in (one_priority, one_fifo)]
        center = float(samples[0].mean() - samples[1].mean())
        half = 1.96 * sqrt(sum(sample.var(ddof=1) / len(sample) for sample in samples))
        ten.append({"center": center, "half": half, "covers": abs(center - honest["mean"]) <= half})

    plot_procedures(honest, ten)
    return {
        "pairs": pairs,
        "common": honest,
        "independent": as_dict(subtract(usual(other_priority), usual(other_fifo))),
        "control": as_dict(subtract(response(priority, start), response(fifo, start))),
        "levels": {"fifo": as_dict(usual(fifo)), "priority": as_dict(usual(priority))},
        "A1_and_A3": ten,
        "A2": {
            "difference": as_dict(subtract(usual(priority, 0), usual(fifo, 0))),
            "fifo": as_dict(usual(fifo, 0)),
            "priority": as_dict(usual(priority, 0)),
        },
    }


def plot_procedures(honest, ten):
    plt.figure(figsize=(9, 3.8))
    low, high = honest["mean"] - honest["half"], honest["mean"] + honest["half"]
    plt.axhspan(low, high, color="green", alpha=0.25, label="честный интервал D, 15 пар с общими числами")
    plt.axhline(0, color="black", linewidth=0.8)
    centers, halves = [row["center"] for row in ten], [row["half"] for row in ten]
    plt.errorbar(range(1, len(ten) + 1), centers, yerr=halves, fmt="o", capsize=4, label="процедура A1")
    plt.xticks(range(1, len(ten) + 1))
    plt.xlabel("Номер пары seed")
    plt.ylabel("Приоритет минус FIFO, мин")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(RESULTS / "procedures.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    L, warmup = part_2()
    R, precision = part_3(L)
    summary = {
        "part_2": warmup,
        "part_3": precision,
        "part_4": part_4(L, R),
        "part_5": part_5(L, R),
    }
    text = json.dumps(summary, ensure_ascii=False, indent=1)
    (RESULTS / "results.json").write_text(text, encoding="utf-8")
    print(text)

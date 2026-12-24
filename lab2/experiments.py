"""Таблицы и графики для отчёта. Запуск: python -m lab2.experiments"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student

from lab2.lab_store_sim import (
    DISCOUNT_MAX,
    N_MAX,
    N_MIN,
    SEEDS,
    evaluate,
    grid_search,
    run_store,
    scipy_by_cashiers,
    scipy_optimization,
)

RESULTS = Path(__file__).parent / "results"
DISCOUNTS = [round(float(d), 2) for d in np.arange(0, DISCOUNT_MAX + 0.01, 0.05)]
RATES = [0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]


def policies_table():
    rows = []
    for n in range(N_MIN, N_MAX + 1):
        for discount in DISCOUNTS:
            rows.append({"num_cashiers": n, "discount": discount, **vars(evaluate(n, discount))})
    with open(RESULTS / "policies.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot_policies(rows):
    figure, (money, wait, share) = plt.subplots(1, 3, figsize=(13, 4))
    for n, style in zip(range(N_MIN, N_MAX + 1), ("o-", "s-", "x--")):
        own = [row for row in rows if row["num_cashiers"] == n]
        money.plot([100 * r["discount"] for r in own], [r["objective"] / 1000 for r in own], style, label=f"касс: {n}")
    money.set(xlabel="Скидка, %", ylabel="Прибыль минус штрафы, тыс. руб. в день")
    money.legend()
    no_discount = [row for row in rows if row["discount"] == 0]
    names = [str(row["num_cashiers"]) for row in no_discount]
    for axis, values, title in (
        (wait, [row["avg_wait"] for row in no_discount], "Среднее ожидание, мин"),
        (share, [100 * row["violation_share"] for row in no_discount], "Ждали дольше 5 минут, %"),
    ):
        bars = axis.bar(names, values)
        axis.bar_label(bars, [f"{value:.2f}".replace(".", ",") for value in values])
        axis.set(xlabel="Число касс", ylabel=title)
    figure.tight_layout()
    figure.savefig(RESULTS / "policies.png", dpi=150)


def two_or_three():
    """Политики A (2 кассы) и B (3 кассы) при разном потоке покупателей."""
    rows = []
    for rate in RATES:
        a, b = evaluate(2, 0, arrival_rate=rate), evaluate(3, 0, arrival_rate=rate)
        rows.append(
            dict(
                rate=rate,
                wait_2=a.avg_wait,
                wait_3=b.avg_wait,
                share_2=a.violation_share,
                share_3=b.violation_share,
                gain_per_hour=(b.objective - a.objective) / 8,
            )
        )
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(RATES, [100 * r["share_2"] for r in rows], "o-", label="политика A, 2 кассы")
    left.plot(RATES, [100 * r["share_3"] for r in rows], "o-", label="политика B, 3 кассы")
    left.axhline(20, color="red", linestyle="--", label="допустимо не больше 20 %")
    left.set(xlabel="Покупателей в минуту", ylabel="Ждали дольше 5 минут, %")
    left.legend()
    right.plot(RATES, [r["gain_per_hour"] for r in rows], "o-", color="green")
    right.set(xlabel="Покупателей в минуту", ylabel="Выгода от третьей кассы, руб. в час")
    for axis in (left, right):
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(RESULTS / "two_or_three.png", dpi=150)
    return rows


def gain(few, many):
    """Насколько целевая функция при many кассах больше, чем при few: среднее за день и 95 %-й интервал."""
    days = [run_store(many, 0, seed).objective - run_store(few, 0, seed).objective for seed in SEEDS]
    half = student.ppf(0.975, len(days) - 1) * np.std(days, ddof=1) / len(days) ** 0.5
    return float(np.mean(days)), float(half)


def limit(rows, key):
    """Поток, при котором доля недовольных достигает 20 % (линейно между точками)."""
    return float(np.interp(0.2, [r[key] for r in rows], RATES))


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    policies = policies_table()
    plot_policies(policies)
    rates = two_or_three()
    summary = dict(
        grid=grid_search(),
        scipy=scipy_optimization(),
        scipy_by_cashiers=scipy_by_cashiers(),
        gain_3_vs_2=gain(2, 3),
        gain_4_vs_3=gain(3, 4),
        limit_2=limit(rates, "share_2"),
        limit_3=limit(rates, "share_3"),
        rates=rates,
    )
    text = json.dumps(summary, ensure_ascii=False, indent=1)
    (RESULTS / "summary.json").write_text(text, encoding="utf-8")
    print(text)

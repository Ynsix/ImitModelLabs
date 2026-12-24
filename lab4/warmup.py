"""Часть 2. График Уэлча и правило выбора точки отсечения."""

import numpy as np

WINDOW = 2000  # W: вызовов в окне наблюдения


def moving_average(values, w):
    """Среднее по окну [j - w, j + w]. У краёв берётся та часть окна, которая есть."""
    total = np.concatenate([[0.0], np.cumsum(values)])
    j = np.arange(len(values))
    left, right = np.maximum(j - w, 0), np.minimum(j + w + 1, len(values))
    return (total[right] - total[left]) / (right - left)


def changes(values, w):
    """|MA(j + 2w) - MA(j)| / MA(j) для всех j, для которых это можно посчитать."""
    average = moving_average(values, w)
    return np.abs(average[2 * w :] - average[: -2 * w]) / average[: -2 * w]


def cutoff(values, w, limit=0.01):
    """Наименьшее k, начиная с которого изменение не больше 1 % при всех j. None — такого k нет."""
    bad = np.flatnonzero(~(changes(values, w) <= limit))
    k = int(bad[-1]) + 2 if len(bad) else 1  # номера вызовов идут с единицы
    return k if k + WINDOW <= len(values) and k <= len(values) - 2 * w else None

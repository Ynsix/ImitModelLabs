"""Среднее ожидание k-го вызова в M/M/N без случайного шума, при p = 0.

Состояние цепи Маркова — сколько вызовов в системе застаёт очередной вызов.
Это предел графика Уэлча при бесконечном числе прогонов. Формула Эрланга здесь не используется.
"""

import numpy as np

SIZE = 400  # больше вызовов в системе при загрузке до 0,9 практически не бывает


def expected_waits(n_calls, n_operators, lam, mu):
    step = np.zeros((SIZE, SIZE))
    for found in range(SIZE):
        # После прихода в системе found + 1 вызов. До следующего прихода часть успеет закончиться.
        probability = 1.0
        for left in range(found + 1, -1, -1):
            next_arrival_first = lam / (lam + min(left, n_operators) * mu)
            step[found, min(left, SIZE - 1)] += probability * next_arrival_first
            probability *= 1 - next_arrival_first
    wait = np.maximum(np.arange(SIZE) - n_operators + 1, 0) / (n_operators * mu)
    state = np.zeros(SIZE)
    state[0] = 1.0  # первый вызов застаёт пустую систему
    result = np.empty(n_calls)
    for k in range(n_calls):
        result[k] = state @ wait
        state = state @ step
    return result

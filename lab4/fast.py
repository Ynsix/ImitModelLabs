"""Быстрый расчёт тысяч прогонов сразу на NumPy. Нужен только для графика разгона.

Правила те же, что в модели на SimPy: свободный оператор берёт первого VIP,
а если VIP не ждёт, то первого обычного. Совпадение проверяет test_plan.py.
"""

import numpy as np


def waits(arrival, service, vip, n_operators):
    """Ожидания вызовов. Строка — прогон, столбец — номер вызова в порядке прихода."""
    runs, n_calls = arrival.shape
    row = np.arange(runs)
    free = np.zeros((runs, n_operators))  # когда освободится каждый оператор
    order = np.argsort(~vip, axis=1, kind="stable")  # сначала все VIP, потом все обычные
    n_vip = vip.sum(axis=1)
    next_vip, next_usual = np.zeros(runs, int), n_vip.copy()
    # Лишний столбец с бесконечностью: в этой группе больше никого нет
    order = np.hstack([order, np.full((runs, 1), n_calls)])
    arrival = np.hstack([arrival, np.full((runs, 1), np.inf)])
    result = np.empty((runs, n_calls))

    for _ in range(n_calls):
        operator = free.argmin(axis=1)
        now = free[row, operator]
        vip_call = np.where(next_vip < n_vip, order[row, next_vip], n_calls)
        usual_call = order[row, next_usual]
        vip_arrival, usual_arrival = arrival[row, vip_call], arrival[row, usual_call]
        take_vip = (vip_arrival <= now) | (vip_arrival < usual_arrival)
        call = np.where(take_vip, vip_call, usual_call)
        begin = np.maximum(now, arrival[row, call])
        result[row, call] = begin - arrival[row, call]
        free[row, operator] = begin + service[row, call]
        next_vip += take_vip
        next_usual += ~take_vip
    return result


TAIL = 500  # вызовы после конца прогона: без них последних обычных некому обгонять


def average_curve(seed, runs, n_calls, n_operators, lam, mu, vip_share=0.0, batch=1000):
    """Среднее ожидание обычных вызовов по каждому номеру, усреднённое по прогонам."""
    rng = np.random.default_rng(seed)
    shape = (batch, n_calls + TAIL)
    total, count = np.zeros(shape[1]), np.zeros(shape[1])
    for _ in range(runs // batch):
        arrival = rng.exponential(1 / lam, shape).cumsum(axis=1)
        service = rng.exponential(1 / mu, shape)
        vip = rng.random(shape) < vip_share
        total += (waits(arrival, service, vip, n_operators) * ~vip).sum(axis=0)
        count += (~vip).sum(axis=0)
    return (total / count)[:n_calls]

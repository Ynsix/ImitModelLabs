"""Магазин с несколькими кассами: модель на SimPy и подбор политики. Вариант 8."""

from dataclasses import dataclass
from statistics import mean

import numpy as np
import simpy
from scipy.optimize import minimize, minimize_scalar

# Вариант 8
N_MIN, N_MAX = 2, 4
DISCOUNT_MAX = 0.15

SIM_TIME = 8 * 60.0  # рабочий день, мин
ARRIVAL_RATE = 1.0  # покупателей в минуту
BASE_SERVICE_TIME = 0.3  # минут на один товар
AVG_PRICE = 200.0  # средняя цена товара, руб.
MARGIN = 0.3  # доля прибыли в выручке
T_SLA = 5.0  # допустимое ожидание, мин
PENALTY_PER_VIOLATION = 50.0  # руб.
MAX_ITEMS = 10

SEEDS = range(1, 31)  # 30 рабочих дней, одинаковых для всех политик


@dataclass
class Result:
    avg_wait: float  # среднее ожидание, мин
    violation_share: float  # доля ожидавших дольше T_SLA
    profit: float
    penalty: float
    objective: float  # прибыль минус штрафы
    load: float  # доля времени, когда кассы заняты
    queue: float  # средняя длина очереди
    lost: float  # ушли без покупки, потому что магазин закрылся


def make_check(rng):
    """Число товаров от 1 до 10 (Пуассон + 1) и сумма чека до скидки."""
    n_items = min(1 + rng.poisson(4), MAX_ITEMS)
    prices = rng.uniform(0.5 * AVG_PRICE, 1.5 * AVG_PRICE, n_items)
    return n_items, prices.sum()


def run_store(num_cashiers, discount, seed=42, arrival_rate=ARRIVAL_RATE, sim_time=SIM_TIME):
    """Один рабочий день. Случайные числа берутся только в момент прихода покупателя,
    поэтому при одном seed все политики получают одних и тех же покупателей."""
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    cashiers = simpy.Resource(env, capacity=num_cashiers)
    waits, profits, in_queue = [], [], {}
    busy = 0.0  # суммарное время работы касс до закрытия

    def customer(name, n_items, gross):
        nonlocal busy
        in_queue[name] = env.now
        with cashiers.request() as request:
            yield request
            waits.append(env.now - in_queue.pop(name))
            revenue = gross * (1 - discount)
            profits.append(revenue * MARGIN)
            service_time = n_items * BASE_SERVICE_TIME
            busy += min(service_time, sim_time - env.now)
            yield env.timeout(service_time)

    def source():
        name = 0
        while True:
            yield env.timeout(rng.exponential(1 / arrival_rate))
            name += 1
            env.process(customer(name, *make_check(rng)))

    env.process(source())
    env.run(until=sim_time)

    # Кто не дождался кассы до закрытия, ничего не купил, но ждал и тоже недоволен
    all_waits = waits + [sim_time - arrival for arrival in in_queue.values()]
    if not all_waits:
        return Result(0, 0, 0, 0, 0, 0, 0, 0)
    violations = sum(wait > T_SLA for wait in all_waits)
    profit, penalty = sum(profits), violations * PENALTY_PER_VIOLATION
    return Result(
        avg_wait=mean(all_waits),
        violation_share=violations / len(all_waits),
        profit=profit,
        penalty=penalty,
        objective=profit - penalty,
        load=busy / (num_cashiers * sim_time),
        queue=sum(all_waits) / sim_time,
        lost=len(in_queue),
    )


def evaluate(num_cashiers, discount, **options):
    """Средние показатели политики за 30 дней."""
    days = [run_store(num_cashiers, discount, seed, **options) for seed in SEEDS]
    return Result(*(float(mean(getattr(day, name) for day in days)) for name in vars(days[0])))


def simulate(policy_params):
    """Целевая функция для политики {"num_cashiers": ..., "discount": ...}."""
    num_cashiers = int(np.clip(round(policy_params["num_cashiers"]), N_MIN, N_MAX))
    discount = float(np.clip(policy_params["discount"], 0, DISCOUNT_MAX))
    return evaluate(num_cashiers, discount).objective


def grid_search(step=0.05):
    """Вариант А: перебор всех касс и скидок с шагом 5 %."""
    discounts = np.arange(0, DISCOUNT_MAX + step / 2, step)
    policies = [(n, round(float(d), 2)) for n in range(N_MIN, N_MAX + 1) for d in discounts]
    return max(policies, key=lambda policy: simulate(dict(num_cashiers=policy[0], discount=policy[1])))


def scipy_optimization():
    """Вариант Б из шаблона: касса и скидка подбираются вместе методом Нелдера — Мида."""

    def objective_vec(x):
        return -simulate(dict(num_cashiers=x[0], discount=x[1]))

    x0 = [(N_MIN + N_MAX) / 2, DISCOUNT_MAX / 2]
    x = minimize(objective_vec, x0, method="Nelder-Mead", options={"maxiter": 30}).x
    return int(np.clip(round(x[0]), N_MIN, N_MAX)), float(np.clip(x[1], 0, DISCOUNT_MAX))


def scipy_by_cashiers():
    """Для каждого числа касс отдельно подбирается скидка, затем выбирается лучшая пара."""
    best = {}
    for n in range(N_MIN, N_MAX + 1):
        found = minimize_scalar(
            lambda d, n=n: -simulate(dict(num_cashiers=n, discount=d)),
            bounds=(0, DISCOUNT_MAX),
            method="bounded",
            options={"xatol": 0.001},
        )
        best[n, round(float(found.x), 3)] = -found.fun
    return max(best, key=best.get)


if __name__ == "__main__":
    print("Перебор по сетке:              ", grid_search())
    print("SciPy, касса и скидка вместе:  ", scipy_optimization())
    print("SciPy, отдельно для каждой N:  ", scipy_by_cashiers())

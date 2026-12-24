import numpy as np
import pytest

from lab2.lab_store_sim import BASE_SERVICE_TIME, evaluate, make_check, run_store


def test_same_seed_gives_same_day():
    assert run_store(2, 0.1, seed=7) == run_store(2, 0.1, seed=7)


def test_check_has_one_to_ten_items():
    rng = np.random.default_rng(1)
    items = [make_check(rng)[0] for _ in range(10_000)]
    assert min(items) == 1 and max(items) == 10


def test_discount_changes_profit_but_not_queue():
    full, discounted = run_store(3, 0), run_store(3, 0.15)
    assert discounted.avg_wait == full.avg_wait
    assert discounted.profit == pytest.approx(0.85 * full.profit)


def test_more_cashiers_less_waiting():
    waits = [evaluate(n, 0).avg_wait for n in (2, 3, 4)]
    assert waits[0] > waits[1] > waits[2]


def test_one_cashier_matches_pollaczek_khinchine_formula():
    """Для одной кассы среднее ожидание известно: W = λ·E[S²] / (2·(1 − λ·E[S]))."""
    rate = 0.4
    rng = np.random.default_rng(2)
    service = np.array([make_check(rng)[0] for _ in range(200_000)]) * BASE_SERVICE_TIME
    theory = rate * np.mean(service**2) / (2 * (1 - rate * service.mean()))
    model = np.mean([run_store(1, 0, seed, rate, sim_time=50_000).avg_wait for seed in range(5)])
    assert model == pytest.approx(theory, rel=0.05)

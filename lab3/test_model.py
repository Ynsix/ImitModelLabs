"""Проверки модели. Первые три теста без случайности, остальные статистические.

Уровень 99 % выбран заранее: seed зафиксированы, а лишние ложные срабатывания не нужны.
"""

from statistics import mean

import pytest

from lab3.model import Call, CallCenter, generate_calls
from lab3.stats import erlang_c, interval

N, MU, RHO = 3, 0.25, 0.8
LAM = RHO * N * MU
SEEDS = range(1, 21)
CALLS, WARMUP = 6000, 1000


def starts(calls, n_operators=1):
    CallCenter(n_operators).run(calls)
    return [call.start for call in calls]


# Часть 2. Детерминированные проверки


def test_calls_are_conserved():
    """Пришло = обслужено + в очереди + на приборах. Очередь и приборы считает SimPy."""
    center = CallCenter(2)
    calls = generate_calls(1, 200, lam=1.0, mu=0.25, vip_share=0.2)
    center.run(calls, until=100)
    arrived = sum(call.arrival <= 100 for call in calls)
    served = sum(call.end is not None for call in calls)
    assert len(center.operators.queue) > 0
    assert arrived == served + len(center.operators.queue) + center.operators.count


def test_vip_is_second_and_does_not_interrupt():
    assert starts([Call(0, 5), Call(1, 5), Call(2, 5, vip=True)]) == [0, 10, 5]


def test_fifo_inside_priority():
    types = [False, False, True, False, True, True, False, True, False, True]
    calls = [Call(i, 20, vip) for i, vip in enumerate(types)]
    starts(calls)
    for vip in (True, False):
        own = [call.start for call in calls if call.vip == vip]
        assert own == sorted(own)


# Часть 3. Формулы Эрланга


def test_erlang_formula_for_one_operator():
    p_wait, wait = erlang_c(lam=0.2, mu=0.25, n=1)
    assert p_wait == pytest.approx(0.8)
    assert wait == pytest.approx(0.8 / (0.25 - 0.2))


def test_waiting_matches_erlang():
    waits = []
    for seed in SEEDS:
        calls = CallCenter(N).run(generate_calls(seed, CALLS, LAM, MU))
        waits.append(mean(call.wait for call in calls[WARMUP:]))
    assert erlang_c(LAM, MU, N)[1] in interval(waits, 0.99)


# Часть 4. Приоритет VIP


def repeat(vip_share, vip_first=True):
    """Показатели каждого повторения: ожидание, длина очереди, загрузка."""
    rows = []
    for seed in SEEDS:
        center = CallCenter(N, vip_first)
        calls = center.run(generate_calls(seed, CALLS, LAM, MU, vip_share))
        window, time = calls[WARMUP:], center.env.now
        rows.append(
            dict(
                all=mean(call.wait for call in window),
                vip=mean(call.wait for call in window if call.vip),
                usual=mean(call.wait for call in window if not call.vip),
                every=mean(call.wait for call in calls),
                queue=center.queue_area / time,
                load=sum(call.end - call.start for call in calls) / (N * time),
            )
        )
    return rows


@pytest.fixture(scope="module")
def priority():
    return repeat(0.2)


def test_priority_does_not_change_total_waiting(priority):
    """Закон сохранения: приоритет перераспределяет ожидание, но не меняет общее среднее."""
    fifo = repeat(0.2, vip_first=False)
    difference = interval([a["all"] - b["all"] for a, b in zip(priority, fifo)], 0.99)
    assert 0 in difference
    assert difference.half < 0.05 * mean(row["all"] for row in fifo)


def test_little_law(priority):
    """Средняя длина очереди = λ × среднее ожидание. Очередь измерена по времени, а не по вызовам."""
    assert 0 in interval([row["queue"] - LAM * row["every"] for row in priority], 0.99)


def test_vip_waits_less_than_usual(priority):
    for low, high in (("vip", "all"), ("all", "usual")):
        gap = interval([row[high] - row[low] for row in priority], 0.99)
        assert gap.center - gap.half > 0


def test_usual_calls_wait_longer_when_vip_share_grows():
    usual = [[row["usual"] for row in repeat(p)] for p in (0.1, 0.3)]
    growth = interval([b - a for a, b in zip(*usual)], 0.99)
    assert growth.center - growth.half > 0


def test_load_matches_theory(priority):
    assert RHO in interval([row["load"] for row in priority], 0.99)

"""Call-центр на SimPy: N операторов, общая очередь, VIP без вытеснения."""

import random
from dataclasses import dataclass

import simpy


@dataclass
class Call:
    arrival: float
    service: float
    vip: bool = False
    start: float | None = None  # начало разговора
    end: float | None = None  # оператор освободился

    @property
    def wait(self):
        return self.start - self.arrival


def generate_calls(seed, n_calls, lam, mu, vip_share=0.0):
    """Список вызовов. lam и mu — интенсивности (вызовов в минуту), а не средние времена."""
    rng = random.Random(seed)
    calls, now = [], 0.0
    for _ in range(n_calls):
        now += rng.expovariate(lam)
        calls.append(Call(now, rng.expovariate(mu), rng.random() < vip_share))
    return calls


class CallCenter:
    def __init__(self, n_operators, vip_first=True):
        self.env = simpy.Environment()
        self.operators = simpy.PriorityResource(self.env, capacity=n_operators)
        self.vip_first = vip_first
        self.calls = []
        # Площадь под графиком длины очереди: нужна для закона Литтла
        self.queue_area = self.queue_length = self.queue_changed_at = 0

    def run(self, calls, until=None):
        self.env.process(self._source(calls))
        self.env.run(until)
        return self.calls

    def _source(self, calls):
        for call in calls:
            yield self.env.timeout(call.arrival - self.env.now)
            self.calls.append(call)
            self.env.process(self._talk(call))

    def _talk(self, call):
        priority = 0 if call.vip and self.vip_first else 1
        self._change_queue(+1)
        with self.operators.request(priority=priority) as request:
            yield request
            self._change_queue(-1)
            call.start = self.env.now
            yield self.env.timeout(call.service)
            call.end = self.env.now

    def _change_queue(self, change):
        self.queue_area += self.queue_length * (self.env.now - self.queue_changed_at)
        self.queue_changed_at = self.env.now
        self.queue_length += change

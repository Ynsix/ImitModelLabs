"""Формулы Эрланга C и доверительный интервал."""

from dataclasses import dataclass
from math import factorial, sqrt
from statistics import mean, stdev

from scipy.stats import t as student


def erlang_c(lam, mu, n):
    """Вероятность ожидания P_w и среднее ожидание W_q для системы M/M/N."""
    a = lam / mu
    rho = a / n
    if rho >= 1:
        raise ValueError("Загрузка должна быть меньше 1")
    last = a**n / factorial(n) / (1 - rho)
    p_wait = last / (sum(a**k / factorial(k) for k in range(n)) + last)
    return p_wait, p_wait / (n * mu - lam)


@dataclass
class Interval:
    center: float
    half: float
    sd: float
    n: int

    def __contains__(self, value):
        return abs(value - self.center) <= self.half

    def __str__(self):
        return f"{self.center:.3f} ± {self.half:.3f}"


def interval(values, level=0.95):
    """Интервал по независимым повторениям с квантилем Стьюдента."""
    n, sd = len(values), stdev(values)
    return Interval(mean(values), student.ppf((1 + level) / 2, n - 1) * sd / sqrt(n), sd, n)

import numpy as np
import pytest

from lab3.model import CallCenter, generate_calls
from lab3.stats import erlang_c, interval
from lab4.chain import expected_waits
from lab4.fast import waits
from lab4.warmup import cutoff, moving_average


@pytest.mark.parametrize("vip_share, n_operators", [(0, 3), (0.2, 3), (0.5, 2)])
def test_fast_calculation_equals_simpy_model(vip_share, n_operators):
    runs = [generate_calls(seed, 2000, 0.2 * n_operators, 0.25, vip_share) for seed in range(3)]
    arrival, service, vip = (
        np.array([[getattr(call, name) for call in calls] for calls in runs])
        for name in ("arrival", "service", "vip")
    )
    expected = [[call.wait for call in CallCenter(n_operators).run(calls)] for calls in runs]
    assert waits(arrival, service, vip, n_operators) == pytest.approx(np.array(expected))


def test_chain_starts_from_zero_and_reaches_erlang():
    curve = expected_waits(6000, 3, lam=0.6, mu=0.25)
    assert curve[0] == 0
    assert curve[-1] == pytest.approx(erlang_c(0.6, 0.25, 3)[1])


def test_moving_average_uses_available_part_of_window():
    assert moving_average([1, 2, 3, 4, 5], 1) == pytest.approx([1.5, 2, 3, 4, 4.5])


def test_cutoff_finds_shelf():
    """Для прямой MA(j) = j, поэтому изменение 40 / j не больше 1 % начиная с j = 4000."""
    assert cutoff(np.arange(1.0, 6001), 20) == 4000


def test_cutoff_reports_that_there_is_no_shelf():
    assert cutoff(2 + np.sin(np.arange(6000) / 50), 20) is None


def test_interval_uses_student_quantile():
    found = interval([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert found.center == 5.5
    assert found.half == pytest.approx(2.262 * 3.0277 / 10**0.5, rel=1e-3)

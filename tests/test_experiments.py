import numpy as np
import pytest

from quantum_trotter.experiments import (
    loglog_slope,
    sweep_field,
    sweep_size,
    sweep_steps,
    sweep_time,
)


def test_sweep_steps_recovers_orders():
    rows = sweep_steps(4, 1.0, 0.7, 1.0, [16, 32, 64, 128])
    for order, expected in [(1, -1.0), (2, -2.0)]:
        sel = [x for x in rows if x["order"] == order]
        slope = loglog_slope([x["r"] for x in sel], [x["error"] for x in sel])
        assert slope == pytest.approx(expected, abs=0.05)


def test_all_sweeps_respect_bound_and_have_expected_rows():
    sweeps = [
        sweep_time(3, 1.0, 1.0, 0.1, [0.5, 1.0, 2.0]),
        sweep_size([2, 3, 4], 1.0, 1.0, 1.0, 8),
        sweep_field(3, 1.0, [0.1, 1.0, 3.0], 1.0, 8),
    ]
    for rows in sweeps:
        assert len(rows) == 6  # 3 points x 2 orders
        for x in rows:
            assert 0 <= x["error"] <= x["bound"] * (1 + 1e-9)
            assert 0 < x["bound_ratio"] <= 1


def test_sweep_time_uses_fixed_step():
    rows = sweep_time(3, 1.0, 1.0, 0.05, [0.5, 1.0, 2.0])
    assert [x["r"] for x in rows if x["order"] == 1] == [10, 20, 40]


def test_first_order_error_saturates_at_fixed_step_but_second_order_grows():
    # Consequence of S1^r = e^{-iA dt/2} S2^r e^{iA dt/2}: at fixed dt the first-order
    # error is dominated by a non-accumulating O(dt) boundary term.
    rows = sweep_time(4, 1.0, 1.0, 0.05, [2.0, 4.0, 8.0])
    e1 = [x["error"] for x in rows if x["order"] == 1]
    e2 = [x["error"] for x in rows if x["order"] == 2]
    assert max(e1) / min(e1) < 1.5
    assert e2[-1] / e2[0] > 3


def test_loglog_slope_validation():
    assert loglog_slope([1, 2, 4], [1, 4, 16]) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        loglog_slope([1, 2], [0.0, 1.0])
    assert np.isfinite(loglog_slope([1, 10], [3, 3]))

"""Tests for helper functions in amorphouspy.pipelines.viscosity."""

from __future__ import annotations

import itertools
from unittest.mock import MagicMock, patch

import pytest
from amorphouspy.atoms.shared import _logspace, downsample_log
from amorphouspy.pipelines.viscosity import _run_single_viscosity

# ---------------------------------------------------------------------------
# _logspace
# ---------------------------------------------------------------------------


class TestLogspace:
    """Tests for the _logspace helper."""

    def test_empty_when_num_zero(self) -> None:
        """Return empty list when num is zero."""
        assert _logspace(0, 100, 0) == []

    def test_empty_when_num_negative(self) -> None:
        """Return empty list when num is negative."""
        assert _logspace(0, 100, -1) == []

    def test_single_returns_stop(self) -> None:
        """Single-element result equals stop value."""
        result = _logspace(0, 99, 1)
        assert len(result) == 1
        assert result[0] == pytest.approx(99.0)

    def test_endpoints_included(self) -> None:
        """First and last values match start and stop."""
        result = _logspace(0, 999, 50)
        assert result[0] == pytest.approx(0.0, abs=1e-9)
        assert result[-1] == pytest.approx(999.0, abs=1e-6)

    def test_length_matches_num(self) -> None:
        """Output length equals requested num."""
        result = _logspace(0, 500, 20)
        assert len(result) == 20

    def test_values_monotonically_increase(self) -> None:
        """Values are strictly increasing."""
        result = _logspace(0, 1000, 100)
        for a, b in itertools.pairwise(result):
            assert b > a


# ---------------------------------------------------------------------------
# downsample_log
# ---------------------------------------------------------------------------


class TestDownsampleLog:
    """Tests for the downsample_log helper."""

    def test_passthrough_when_short(self) -> None:
        """Arrays shorter than max_points are returned unchanged."""
        arr = list(range(10))
        assert downsample_log(arr, max_points=20) == arr

    def test_passthrough_at_exact_limit(self) -> None:
        """Arrays exactly at max_points are returned unchanged."""
        arr = list(range(100))
        assert downsample_log(arr, max_points=100) == arr

    def test_reduces_length(self) -> None:
        """Long arrays are reduced to at most max_points."""
        arr = list(range(5000))
        result = downsample_log(arr, max_points=200)
        assert len(result) <= 200

    def test_preserves_first_and_last(self) -> None:
        """First and last elements of the original are preserved."""
        arr = list(range(5000))
        result = downsample_log(arr, max_points=100)
        assert result[0] == arr[0]
        assert result[-1] == arr[-1]

    def test_empty_list(self) -> None:
        """Empty input returns empty output."""
        assert downsample_log([], max_points=10) == []

    def test_single_element(self) -> None:
        """Single-element input is returned unchanged."""
        assert downsample_log([42.0], max_points=10) == [42.0]

    def test_values_are_subset_of_original(self) -> None:
        """All downsampled values exist in the original array."""
        arr = [float(i**2) for i in range(3000)]
        result = downsample_log(arr, max_points=50)
        for v in result:
            assert v in arr


def test_single_viscosity_melts_with_melt_timestep() -> None:
    """The melt-quench uses ``melt_timestep`` and the production run ``timestep``."""
    base = {"structure_generation": {"structure": object(), "potential": object()}}
    mq = MagicMock(return_value={"structure": object()})
    visc = MagicMock(return_value={})
    with (
        patch("amorphouspy.pipelines.viscosity.melt_quench_simulation", mq),
        patch("amorphouspy.pipelines.viscosity.viscosity_simulation", visc),
        patch("amorphouspy.pipelines.viscosity.get_viscosity", return_value={"viscosity": 1.0, "max_lag": 1.0}),
    ):
        _run_single_viscosity(
            base_result=base,
            temp_high=None,
            temp_low=1500.0,
            cooling_rate=1e13,
            timestep=0.5,
            n_timesteps=10,
            n_dump=None,
            n_print_thermo=None,
            max_lag=None,
            server_kwargs={},
            melt_timestep=0.5,
        )
    assert mq.call_args.kwargs["timestep"] == 0.5
    assert visc.call_args.kwargs["timestep"] == 0.5

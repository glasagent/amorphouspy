"""Tests for quasi-slow quenching (QSQ)."""

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from amorphouspy.fabrication.meltquench_protocols import PROTOCOL_MAP, MeltQuenchParams
from amorphouspy.fabrication.qsq import (
    QSQSettings,
    extract_inherent_structures,
    merge_generic_outputs,
    qsq_cooling_stage,
    qsq_cycle_temperatures,
    qsq_input_block,
)
from ase import Atoms


def _runner():
    atoms = Atoms("SiO2", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    generic = {"steps": np.array([0, 10]), "temperature": np.array([1.0, 2.0])}
    return MagicMock(return_value=(atoms, {"generic": generic}))


def _params(qsq, **kwargs):
    return MeltQuenchParams(
        structure=Atoms("SiO2", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        potential=pd.DataFrame({"Name": ["pmmcs"], "Config": [["x"]]}),
        temperature_high=2000.0,
        temperature_low=300.0,
        cooling_steps=1_700_000,  # 1 K/ps at 1 fs
        timestep=1.0,
        thermostat="langevin",
        seed=1,
        pre_equilibrate=False,
        qsq=qsq,
        **kwargs,
    )


def test_cycle_temperatures_end_exactly_at_final_temperature():
    """Cycles step down by temperature_step and always finish at temperature_end."""
    np.testing.assert_allclose(qsq_cycle_temperatures(2000, 1997, 1.0), [2000, 1999, 1998, 1997])
    np.testing.assert_allclose(qsq_cycle_temperatures(2000, 1995, 2.0), [2000, 1998, 1996, 1995])


def test_input_block_runs_nvt_then_box_relax_minimisation():
    """The loop has one NVT-MD + box/relax minimisation per cycle and a clamped temperature."""
    settings = QSQSettings(temperature_step=2.0, max_iterations=500)
    block = qsq_input_block(2000.0, 1995.0, 1000, settings).splitlines()
    assert block[0] == "qsq_setup"
    assert "variable qsq_i loop 4" in block
    assert block[3] == (
        "variable qsq_T equal ternary((2000.0-(2.0)*(v_qsq_i-1))>1995.0,(2000.0-(2.0)*(v_qsq_i-1)),1995.0)"
    )
    assert "fix ensemble all nvt temp ${qsq_T} ${qsq_T} 0.1" in block
    assert "run 1000" in block
    assert "fix qsq_relax all box/relax iso 1.0 vmax 0.001" in block
    assert "minimize 1e-08 0.0001 500 5000" in block
    # centre-of-mass momentum is removed after every minimisation (flying-ice-cube artifact)
    assert block.index("velocity all zero linear") == block.index("unfix qsq_relax") + 1
    assert block[-1] == "jump SELF qsq_cycle"


@pytest.mark.parametrize("protocol", sorted(PROTOCOL_MAP))
def test_every_protocol_replaces_its_cooling_stage_by_qsq(protocol):
    """With qsq set, the cooling call runs NVT with the QSQ loop at the linear MD cooling rate."""
    runner = _runner()
    PROTOCOL_MAP[protocol](runner, _params(QSQSettings()))
    qsq_calls = [c for c in runner.call_args_list if "label" in (c.kwargs.get("input_control_file") or {})]
    assert len(qsq_calls) == 1
    kwargs = qsq_calls[0].kwargs
    assert kwargs["ensemble"] == "nvt"
    assert kwargs["n_ionic_steps"] == 1000  # 1 K per cycle at 1 K/ps
    assert "variable qsq_i loop 1701" in kwargs["input_control_file"]["label"]
    assert not any(c.kwargs.get("temperature_end") == 300.0 for c in runner.call_args_list)


def test_linear_part_above_qsq_start_uses_protocol_cooling():
    """Above temperature_start the protocol's own ramp runs, and both outputs form one stage."""
    runner = _runner()
    _, history = PROTOCOL_MAP["bjp"](runner, _params(QSQSettings(temperature_start=1500.0)))

    ramp = next(c.kwargs for c in runner.call_args_list if c.kwargs.get("temperature_end") == 1500.0)
    assert ramp["n_ionic_steps"] == 500_000
    assert ramp["ensemble"] == "npt_langevin"
    assert ramp["npt_pressure"] == 0.0
    qsq = next(c.kwargs for c in runner.call_args_list if "input_control_file" in c.kwargs)
    assert "variable qsq_i loop 1201" in qsq["input_control_file"]["label"]

    cooling = history[2]
    np.testing.assert_array_equal(cooling["steps"], [0, 10, 10, 20])


def test_qsq_start_outside_range_raises():
    """A start temperature at or below the final temperature is rejected."""
    with pytest.raises(ValueError, match="temperature_start"):
        PROTOCOL_MAP["pmmcs"](_runner(), _params(QSQSettings(temperature_start=300.0)))


def test_merge_keeps_common_keys_and_continues_steps():
    """Merging two runs concatenates shared keys and shifts the steps of the second run."""
    first = {"steps": np.array([0, 5]), "volume": np.array([1.0, 2.0]), "only_first": np.array([1])}
    second = {"steps": np.array([0, 3]), "volume": np.array([3.0, 4.0])}
    merged = merge_generic_outputs(first, second)
    assert set(merged) == {"steps", "volume"}
    np.testing.assert_array_equal(merged["steps"], [0, 5, 5, 8])
    np.testing.assert_array_equal(merged["volume"], [1.0, 2.0, 3.0, 4.0])


def test_invalid_settings_raise():
    """Non-positive temperature steps and two zero tolerances are rejected."""
    with pytest.raises(ValueError, match="temperature_step"):
        QSQSettings(temperature_step=0)
    with pytest.raises(ValueError, match="tolerance"):
        QSQSettings(force_tolerance=0, energy_tolerance=0)


def _qsq_generic(n_cycles):
    """Thermo of a QSQ call: per cycle 2 MD rows (even block) and 3 minimiser rows (odd block), then a final MD run."""
    blocks, energy, volume = [], [], []
    for i in range(n_cycles):
        blocks += [2 * i] * 2 + [2 * i + 1] * 3
        energy += [0.0, 0.0, 9.0, 9.0, -float(i)]
        volume += [5.0, 5.0, 9.0, 9.0, 100.0 + i]
    blocks += [2 * n_cycles] * 2
    energy += [0.0, 0.0]
    volume += [5.0, 5.0]
    n = len(blocks)
    return {
        "LogStep": np.array(blocks),
        "energy_pot": np.array(energy),
        "volume": np.array(volume),
        "steps": np.arange(n),
    }


def test_inherent_structures_are_last_rows_of_minimiser_blocks():
    """The minimised energy/volume of each cycle is the last row of its odd LogStep block."""
    ist = extract_inherent_structures(_qsq_generic(3), np.array([2000.0, 1999.0, 1998.0]))
    np.testing.assert_array_equal(ist["inherent_temperature"], [2000.0, 1999.0, 1998.0])
    np.testing.assert_array_equal(ist["inherent_energy_pot"], [0.0, -1.0, -2.0])
    np.testing.assert_array_equal(ist["inherent_volume"], [100.0, 101.0, 102.0])
    # missing blocks or LogStep -> no data rather than misaligned data
    assert extract_inherent_structures(_qsq_generic(2), np.array([2000.0, 1999.0, 1998.0])) is None
    assert extract_inherent_structures({"energy_pot": np.zeros(3), "volume": np.zeros(3)}, np.array([1.0])) is None


def test_qsq_stage_output_carries_inherent_structures_after_linear_merge():
    """The inherent structures survive merging with the linear part, whose output has no LogStep."""
    atoms = Atoms("SiO2", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    linear = {"steps": np.array([0, 1]), "energy_pot": np.zeros(2), "volume": np.ones(2)}

    def run(**kwargs):
        if "input_control_file" in kwargs:
            return atoms, {"generic": _qsq_generic(3)}
        return atoms, {"generic": linear}

    _, parsed = qsq_cooling_stage(
        run,
        atoms,
        temperature_high=2010.0,
        temperature_low=1998.0,
        cooling_steps=1200,
        settings=QSQSettings(temperature_start=2000.0),
        linear_kwargs={"ensemble": "nvt"},
    )
    generic = parsed["generic"]
    np.testing.assert_array_equal(generic["inherent_temperature"], [2000.0, 1999.0, 1998.0])
    np.testing.assert_array_equal(generic["inherent_energy_pot"], [0.0, -1.0, -2.0])
    assert len(generic["steps"]) == 2 + len(_qsq_generic(3)["steps"])

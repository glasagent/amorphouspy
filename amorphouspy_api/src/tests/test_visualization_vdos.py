"""Tests for the VDOS analysis: result compaction, model validation and visualization."""

from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np
import pytest
from amorphouspy_api.models import JobSubmission, VdosAnalysis, serialize_atoms
from amorphouspy_api.pipeline import _compact_vdos_result, _run_vdos
from amorphouspy_api.visualization.vdos import compute_debye, prepare_vdos_plots
from ase import Atoms


def _raw_vdos(n_blocks: int = 2, *, infrared: bool = True) -> dict:
    """A minimal ``vdos_simulation`` output: Gaussian bands for Si and O on a 0-40 THz grid."""
    f = np.linspace(0.0, 40.0, 401)
    si = np.exp(-0.5 * ((f - 13.0) / 3.0) ** 2)
    o = np.exp(-0.5 * ((f - 30.0) / 3.0) ** 2)
    norm = np.trapezoid(si + o, f)
    si, o = si / norm, o / norm
    curves = {"total": si + o, "element": {"Si": si, "O": o}, "oxygen": {"O_BO": o}, "qn": {"Si_Q4": si}}
    sem_value = np.nan if n_blocks == 1 else 0.01
    sem = {
        "total": np.full_like(f, sem_value),
        "element": {"Si": np.full_like(f, sem_value), "O": np.full_like(f, sem_value)},
        "oxygen": {"O_BO": np.full_like(f, sem_value)},
        "qn": {"Si_Q4": np.full_like(f, sem_value)},
    }
    eps = 1.0 + 0.5j * np.exp(-0.5 * ((f - 32.0) / 1.0) ** 2)
    return {
        "frequencies_thz": f,
        "vdos": {"no_window": curves, "windowed": curves},
        "vdos_sem": {"no_window": sem, "windowed": sem},
        "lag_ps": np.linspace(0, 1, 11),
        "vacf": {"total": np.linspace(1, 0, 11), "element": {"Si": np.linspace(1, 0, 11)}},
        "groups": {"element": {"Si": np.arange(10), "O": np.arange(10, 30)}, "oxygen": {"O_BO": np.arange(10, 30)}},
        "nve_drift": {
            "energy_drift_mev_per_atom_ps": 1e-4,
            "temperature_mean_k": 299.0,
            "boundary_energy_jump_mev_per_atom": np.array([]),
        },
        "n_blocks": n_blocks,
        "n_frames": 800,
        "dt_fs": 5.0,
        "resolution_thz": 0.1,
        "nyquist_thz": 100.0,
        "normalization": "unit",
        "window": "hann",
        "infrared": {
            "frequencies_thz": f,
            "epsilon": eps,
            "epsilon_sem": np.full_like(eps, np.nan) if n_blocks == 1 else eps * 0.01,
            "refractive_index": np.sqrt(eps).real,
            "extinction": np.sqrt(eps).imag,
            "absorption_cm": np.abs(np.sqrt(eps).imag) * 1e3,
            "reflectivity": np.zeros_like(f),
            "eps_inf": 1.0,
            "volume_a3": 1000.0,
            "charges": np.zeros(30),
        }
        if infrared
        else None,
    }


@pytest.fixture
def config() -> VdosAnalysis:
    return VdosAnalysis(timestep=1.0, thermo_temperatures=[0.0, 100.0, 300.0])


class TestCompactVdosResult:
    """The pipeline output must be JSON-safe and carry the derived quantities."""

    def test_json_safe_with_nan_sem_and_complex_epsilon(self, config: VdosAnalysis) -> None:
        """One block (NaN SEM) and a complex ε still give strict JSON."""
        out = _compact_vdos_result(_raw_vdos(n_blocks=1), config)
        json.dumps(out, allow_nan=False)
        assert out["vdos_sem"]["total"][0] is None
        assert out["infrared"]["epsilon_imag"][320] == pytest.approx(0.5)
        assert "charges" not in out["infrared"]

    def test_groups_reduced_to_counts(self, config: VdosAnalysis) -> None:
        """Per-atom index arrays are replaced by group sizes."""
        out = _compact_vdos_result(_raw_vdos(), config)
        assert out["group_counts"] == {"element": {"Si": 10, "O": 20}, "oxygen": {"O_BO": 20}}

    def test_derived_reduced_vdos_and_thermodynamics(self, config: VdosAnalysis) -> None:
        """Boson peak and thermodynamics come from the windowed total VDOS."""
        out = _compact_vdos_result(_raw_vdos(infrared=False), config)
        assert config.boson_peak_range_thz[0] <= out["reduced"]["boson_peak_thz"] <= config.boson_peak_range_thz[1]
        cv = out["thermodynamics"]["heat_capacity_kb_per_atom"]
        assert cv[0] == pytest.approx(0.0, abs=1e-12)
        assert 0 < cv[1] < cv[2] < 3.0
        assert out["infrared"] is None

    @pytest.mark.parametrize(("charged", "expected"), [(True, True), (False, False)])
    def test_infrared_auto_follows_potential_charges(self, *, charged: bool, expected: bool) -> None:
        """``infrared=None`` enables IR only for potentials with fixed charges."""
        captured = {}

        def fake_simulation(**kwargs: object) -> dict:
            captured.update(kwargs)
            return _raw_vdos(infrared=bool(kwargs["infrared"]))

        def fake_charges(*_args: object) -> None:
            if not charged:
                msg = "no charges"
                raise ValueError(msg)

        submission = JobSubmission(composition={"SiO2": 100}, analyses=[VdosAnalysis(timestep=1.0)])
        result = {"melt_quench": {"final_structure": None}, "structure_generation": {"potential": None}}
        with (
            patch("amorphouspy.properties.vibrational.vdos_simulation", side_effect=fake_simulation),
            patch("amorphouspy.lammps.potentials.potential.charges_from_potential", side_effect=fake_charges),
            patch("amorphouspy_api.pipeline.get_lammps_server_kwargs", return_value={}),
        ):
            out = _run_vdos(submission, submission.analyses[0], result)
        assert captured["infrared"] is expected
        assert (out["infrared"] is not None) is expected


class TestVdosAnalysisModel:
    """Request validation for the VDOS analysis."""

    def test_in_default_analyses(self) -> None:
        """VDOS runs by default."""
        assert "vdos" in {a.type for a in JobSubmission(composition={"SiO2": 100}).analyses}

    def test_production_must_be_whole_blocks(self) -> None:
        """A production that is not a multiple of the block length is rejected before any MD."""
        with pytest.raises(ValueError, match="multiple of block_ps"):
            VdosAnalysis(production_ps=25.0, block_ps=10.0)

    def test_parsed_from_dict(self) -> None:
        """The discriminated union routes ``type: vdos`` to VdosAnalysis."""
        sub = JobSubmission(composition={"SiO2": 100}, analyses=[{"type": "vdos", "temperature": 50}])
        assert isinstance(sub.analyses[0], VdosAnalysis)
        assert sub.analyses[0].temperature == 50


class TestPrepareVdosPlots:
    """Plotly figures and summary for the results page."""

    @staticmethod
    def _stored(**kwargs: object) -> dict:
        config = VdosAnalysis(timestep=1.0, thermo_temperatures=[0.0, 100.0, 300.0])
        return json.loads(json.dumps(_compact_vdos_result(_raw_vdos(**kwargs), config)))

    def test_grouping_buttons_toggle_partials(self) -> None:
        """Each button shows the total plus exactly one grouping's partials."""
        fig = json.loads(prepare_vdos_plots(self._stored())["vdos"])
        names = [t.get("name") for t in fig["data"]]
        buttons = {b["label"]: b["args"][0]["visible"] for b in fig["layout"]["updatemenus"][0]["buttons"]}
        oxygen_visible = {n for n, v in zip(names, buttons["Oxygen species"], strict=True) if v and n}
        assert oxygen_visible == {"Total", "O_BO"}
        initial = {t.get("name") for t in fig["data"] if t["visible"] and t.get("name")}
        assert initial == {"Total", "Si", "O"}

    def test_no_sem_bands_for_single_block(self) -> None:
        """Without a usable SEM (one block) only the curves are drawn."""
        fig = json.loads(prepare_vdos_plots(self._stored(n_blocks=1))["vdos"])
        assert all(t.get("fill") is None for t in fig["data"])

    def test_optional_plots(self) -> None:
        """IR is plotted only when present; the Debye level only with moduli."""
        plots = prepare_vdos_plots(self._stored(infrared=False))
        assert set(plots) == {"vdos", "reduced", "thermodynamics", "summary"}
        assert "boson_peak_over_debye" not in plots["summary"]

        debye = {"debye_level_thz-3": 0.003, "debye_temperature_k": 490.0, "lowest_box_frequency_thz": 1.0}
        plots = prepare_vdos_plots(self._stored(), debye)
        reduced = json.loads(plots["reduced"])
        assert any("Debye" in t["name"] for t in reduced["data"])
        assert plots["summary"]["debye_temperature_k"] == 490.0
        assert "infrared" in plots

    def test_compute_debye_from_stored_structure(self) -> None:
        """The Debye level is computed from the serialised quenched glass and the elastic moduli."""
        silica = Atoms("Si100O200", cell=[16.5] * 3, pbc=True)
        silica.positions = np.random.default_rng(0).uniform(0, 16.5, (300, 3))
        debye = compute_debye(serialize_atoms(silica), {"B": 37.0, "G": 31.0})
        assert debye is not None
        assert 300 < debye["debye_temperature_k"] < 700
        assert compute_debye(serialize_atoms(silica), {}) is None
        assert compute_debye(None, {"B": 37.0, "G": 31.0}) is None

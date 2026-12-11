"""Tests for the VDOS analysis: result compaction, model validation and visualization."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from unittest.mock import patch

import numpy as np
import pytest
from amorphouspy_api.app import app
from amorphouspy_api.database import Job, get_job_store
from amorphouspy_api.models import JobSubmission, VdosAnalysis, serialize_atoms
from amorphouspy_api.pipeline import _compact_atom_vdos, _compact_vdos_result, _run_vdos
from amorphouspy_api.visualization.vdos import atom_band_view, compute_debye, prepare_vdos_plots
from ase import Atoms
from fastapi.testclient import TestClient


def _raw_atom_vdos() -> dict:
    """Per-atom band weights of 30 atoms (Si 0-9, O 10-29) in 1 THz bands up to 100 THz, zero above 40 THz.

    Band 13 is carried by Si 0 alone; band 30 is spread over all oxygens, twice as much on O 10.
    """
    weights = np.zeros((30, 100))
    weights[:, :40] = 1.0 / (30 * 40)
    weights[:, 13] = 0.0
    weights[0, 13] = 1.0 / 40
    weights[:, 30] = 0.0
    weights[10:30, 30] = 1.0 / (40 * 21)
    weights[10, 30] *= 2
    return {"bin_edges_thz": np.arange(101, dtype=float), "weights": weights}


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
        "atom_vdos": _raw_atom_vdos(),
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


class TestAtomVdos:
    """Per-atom band weights: compact storage, band lookup and the endpoint."""

    @staticmethod
    def _stored() -> dict:
        groups = {"element": {"Si": np.arange(10), "O": np.arange(10, 30)}, "oxygen": {"O_BO": np.arange(10, 30)}}
        return json.loads(json.dumps(_compact_atom_vdos(_raw_atom_vdos(), groups)))

    def test_compaction_trims_empty_bands_and_round_trips(self) -> None:
        """Bands beyond the spectrum are dropped; the relative weights decode to 1 for the average atom."""
        stored = self._stored()
        assert stored["bin_edges_thz"][-1] == 40.0
        assert len(stored["band_weight"]) == 40
        assert sum(stored["band_weight"]) == pytest.approx(1.0)
        view = atom_band_view(stored, 5.2)
        assert view["band_thz"] == [5.0, 6.0]
        assert view["relative_weight"] == [1.0] * 30

    def test_band_view_localised_mode(self) -> None:
        """A band carried by one atom gives it all the weight, its group all the share."""
        view = atom_band_view(self._stored(), 13.5, top=2)
        assert view["relative_weight"][0] == pytest.approx(30.0)
        assert view["group_shares"]["element"] == pytest.approx({"Si": 1.0, "O": 0.0})
        assert view["top_atoms"][0] == {"index": 0, "element": "Si", "labels": [], "relative_weight": 30.0}

    def test_band_view_groups_and_labels(self) -> None:
        """Shares add up per grouping; the strongest oxygen carries its oxygen-species label."""
        view = atom_band_view(self._stored(), 30.0)
        assert sum(view["group_shares"]["element"].values()) == pytest.approx(1.0, rel=1e-3)
        assert view["group_shares"]["oxygen"]["O_BO"] == pytest.approx(1.0, rel=1e-3)
        assert view["group_means"]["element"]["Si"] == 0.0
        top = view["top_atoms"][0]
        assert (top["index"], top["element"], top["labels"]) == (10, "O", ["O_BO"])
        assert top["relative_weight"] == pytest.approx(2 * 30 / 21, rel=1e-3)

    def test_band_view_outside_bands_raises(self) -> None:
        """Frequencies beyond the stored bands are rejected."""
        with pytest.raises(ValueError, match="between 0 and 40"):
            atom_band_view(self._stored(), 41.0)

    def test_disabled_without_atom_bin(self, config: VdosAnalysis) -> None:
        """Without per-atom bands from the simulation the stored result has none."""
        raw = _raw_vdos()
        raw["atom_vdos"] = None
        assert _compact_vdos_result(raw, config)["atom_vdos"] is None

    def test_atom_bin_below_resolution_rejected(self) -> None:
        """A band narrower than the resolution 1/block_ps is rejected at submission."""
        with pytest.raises(ValueError, match="atom_bin_thz"):
            VdosAnalysis(block_ps=1.0, production_ps=10.0, atom_bin_thz=0.5)

    def test_endpoint_and_results_stripping(self, config: VdosAnalysis) -> None:
        """The per-atom data is served one band at a time and replaced by its URL in the results."""
        job_id = f"j-vdos-atoms-{uuid.uuid4().hex[:8]}"
        vdos = json.loads(json.dumps(_compact_vdos_result(_raw_vdos(), config)))
        get_job_store().create_job(
            Job(
                job_id=job_id,
                request_hash=f"vdosatoms{job_id}",
                composition="SiO2 100",
                potential="pmmcs",
                status="completed",
                request_data={"composition": {"SiO2": 100}, "potential": "pmmcs", "analyses": [{"type": "vdos"}]},
                progress={"vdos": "completed"},
                result_data={"vdos": vdos},
                completed_at=datetime.now(UTC),
            )
        )
        client = TestClient(app)

        resp = client.get(f"/jobs/{job_id}/vdos/atoms", params={"frequency_thz": 13.2, "top": 1})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["band_thz"] == [13.0, 14.0]
        assert len(body["relative_weight"]) == 30
        assert body["top_atoms"][0]["index"] == 0

        assert client.get(f"/jobs/{job_id}/vdos/atoms", params={"frequency_thz": 99.0}).status_code == 422
        assert client.get("/jobs/no-such-job/vdos/atoms", params={"frequency_thz": 1.0}).status_code == 404

        for url, key in ((f"/jobs/{job_id}/results", "analyses"), (f"/jobs/{job_id}/results/vdos", None)):
            data = client.get(url).json()
            stored = data[key]["vdos"] if key else data["vdos"]
            assert stored["atom_vdos"] == {"url": f"/jobs/{job_id}/vdos/atoms?frequency_thz={{frequency_thz}}"}
            assert "frequencies_thz" in stored

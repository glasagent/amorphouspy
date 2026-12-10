"""Tests for the MACE (symmetrix) potential and its run-time model extraction."""

import subprocess
from pathlib import Path

import pytest
from amorphouspy.lammps.potentials import mace_potential
from amorphouspy.lammps.potentials.mace_potential import generate_mace_potential, prepare_run_directory
from amorphouspy.lammps.potentials.potential import generate_potential
from amorphouspy.lammps.runner import get_lammps_command


def _nas_atoms_dict() -> dict:
    return {"atoms": [{"element": "Si"}, {"element": "O"}, {"element": "Na"}]}


@pytest.fixture
def fake_extractor(monkeypatch, tmp_path):
    """Replace symmetrix_extract_mace by a stub that writes the requested output file."""
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        Path(command[command.index("-o") + 1]).write_text("{}")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(mace_potential.subprocess, "run", run)
    monkeypatch.setenv("AMORPHOUSPY_MACE_CACHE", str(tmp_path / "cache"))
    model = tmp_path / "my-model.model"
    model.write_text("model")
    return model, calls


def test_generate_potential_mace_config():
    """The Config maps the atom map before read_data and references the model relative to the run directory."""
    potential = generate_potential(_nas_atoms_dict(), potential_type="mace")
    config = potential["Config"].iloc[0]
    species = potential["Species"].iloc[0]
    # lammpsparser places the potential's units line before read_data (atom_modify map is not allowed after it)
    assert any(line.startswith("units metal\natom_modify map yes") for line in config)
    assert "pair_style symmetrix/mace/foundation\n" in config
    name = f"mace-mp-0b3-medium-{'-'.join(sorted(species))}.json"
    assert f'pair_coeff * * "{name}" {" ".join(species)}\n' in config


def test_generate_mace_potential_float32_and_invalid_precision():
    """float32 selects the fp32 pair style; other precisions are rejected."""
    config = generate_mace_potential(_nas_atoms_dict(), precision="float32")["Config"].iloc[0]
    assert "pair_style symmetrix/mace/foundation/float32\n" in config
    with pytest.raises(ValueError, match="precision"):
        generate_mace_potential(_nas_atoms_dict(), precision="float16")


def test_prepare_run_directory_extracts_once_and_links(fake_extractor, tmp_path):
    """The model is extracted once per element set and linked into every run directory."""
    model, calls = fake_extractor
    potential = generate_potential(_nas_atoms_dict(), potential_type="mace", model_path=model)
    name = potential["Filename"].iloc[0][0]
    assert name == "my-model-Na-O-Si.json"
    for run in ("run1", "run2"):
        prepare_run_directory(potential, tmp_path / run)
        assert (tmp_path / run / name).resolve().read_text() == "{}"
    assert len(calls) == 1
    assert calls[0][calls[0].index("-s") + 1 : calls[0].index("-o")] == ["Na", "O", "Si"]


def test_prepare_run_directory_uses_model_from_environment(fake_extractor, monkeypatch, tmp_path):
    """Without model_path the model comes from $AMORPHOUSPY_MACE_MODEL where LAMMPS runs."""
    model, calls = fake_extractor
    potential = generate_potential(_nas_atoms_dict(), potential_type="mace")
    monkeypatch.delenv("AMORPHOUSPY_MACE_MODEL", raising=False)
    with pytest.raises(FileNotFoundError, match="AMORPHOUSPY_MACE_MODEL"):
        prepare_run_directory(potential, tmp_path / "run")
    monkeypatch.setenv("AMORPHOUSPY_MACE_MODEL", str(model))
    prepare_run_directory(potential, tmp_path / "run")
    assert calls[0][calls[0].index("-m") + 1] == str(model)


def test_prepare_run_directory_skips_extracted_json(fake_extractor, tmp_path):
    """An already extracted .json is referenced by absolute path and not extracted again."""
    _, calls = fake_extractor
    extracted = tmp_path / "extracted.json"
    extracted.write_text("{}")
    potential = generate_potential(_nas_atoms_dict(), potential_type="mace", model_path=extracted)
    assert any(f'"{extracted}"' in line for line in potential["Config"].iloc[0])
    prepare_run_directory(potential, tmp_path / "run")
    assert calls == []


def test_get_lammps_command_for_mace(monkeypatch):
    """MACE runs with the Kokkos command (overridable); classical potentials keep lmp_mpi."""
    potential = generate_potential(_nas_atoms_dict(), potential_type="mace")
    monkeypatch.delenv("AMORPHOUSPY_MACE_LAMMPS_COMMAND", raising=False)
    assert get_lammps_command({"cores": 2}, potential=potential) == (
        "mpiexec -n 2 lmp -k on g 2 -sf kk -pk kokkos newton on neigh half -in lmp.in"
    )
    monkeypatch.setenv("AMORPHOUSPY_MACE_LAMMPS_COMMAND", "/opt/lmp -k on g {cores} -sf kk -in lmp.in")
    assert get_lammps_command({"cores": 1}, potential=potential) == "/opt/lmp -k on g 1 -sf kk -in lmp.in"
    classical = generate_potential(_nas_atoms_dict(), potential_type="pmmcs")
    assert get_lammps_command({"cores": 2}, potential=classical) == "mpiexec -n 2 lmp_mpi -in lmp.in"

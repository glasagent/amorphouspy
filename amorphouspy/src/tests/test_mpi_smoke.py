"""Smoke test for multi-rank LAMMPS through MPI.

Exercises the same ``mpiexec`` launch as the workflows on a tiny system, so a
broken MPI transport stack (e.g. UCX failing to open a network device) shows up
as a fast, clearly named failure.
"""

import shlex
import shutil
import subprocess
from pathlib import Path

from amorphouspy.lammps.runner import get_lammps_command

LJ_INPUT = """\
units lj
lattice fcc 0.8442
region box block 0 4 0 4 0 4
create_box 1 box
create_atoms 1 box
mass 1 1.0
velocity all create 1.0 1
pair_style lj/cut 2.5
pair_coeff 1 1 1.0 1.0 2.5
fix 1 all nve
run 20
"""


def _ucx_devices() -> str:
    ucx_info = shutil.which("ucx_info")
    if ucx_info is None:
        return "ucx_info not found"
    result = subprocess.run([ucx_info, "-d"], capture_output=True, text=True, check=False)  # noqa: S603
    devices = sorted({line.split(":", 1)[1].strip() for line in result.stdout.splitlines() if "Device:" in line})
    return ", ".join(devices) or "none"


def test_lammps_runs_on_two_mpi_ranks(tmp_path: Path) -> None:
    """Two MPI ranks complete a short LJ run."""
    (tmp_path / "lmp.in").write_text(LJ_INPUT)
    result = subprocess.run(  # noqa: S603
        shlex.split(get_lammps_command({"cores": 2})),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, (
        f"mpiexec exited with {result.returncode}\n"
        f"UCX devices: {_ucx_devices()}\n"
        f"stdout:\n{result.stdout[-2000:]}\nstderr:\n{result.stderr[-4000:]}"
    )
    assert "Total # of neighbors" in result.stdout

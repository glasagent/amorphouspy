# MACE Potential

MACE is an equivariant message-passing machine-learned interatomic potential. `amorphouspy` runs MACE models in LAMMPS through [symmetrix](https://github.com/wcwitt/symmetrix) (`pair_style symmetrix/mace/foundation`), a LAMMPS plugin with Kokkos GPU support. The default model is the MIT-licensed universal foundation model **MACE-MP-0b3 (medium)**. Like the classical potentials it needs no charges, but it is far more expensive per atom and step and is meant to run on GPUs.

MACE is **opt-in**: `select_potential()` never chooses it automatically. Use it by passing `potential_type="mace"` explicitly.

---

## References

> I. Batatia, D. P. Kovács, G. N. C. Simm, C. Ortner, G. Csányi. "MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields", *NeurIPS* **35** (2022). [arXiv:2206.07697](https://arxiv.org/abs/2206.07697)

> I. Batatia et al. "A foundation model for atomistic materials chemistry", *J. Chem. Phys.* **163**, 184110 (2025). [DOI:10.1063/5.0297006](https://doi.org/10.1063/5.0297006)

---

## Prerequisites

The pixi environment's conda-forge LAMMPS cannot run MACE. Running it needs:

- a LAMMPS build with symmetrix and Kokkos (CUDA for GPUs),
- `symmetrix_extract_mace` (Python package `symmetrix[mace]`) on `PATH`,
- a MACE model file, e.g. [`mace-mp-0b3-medium.model`](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_mp_0b3).

All three only need to exist **where LAMMPS runs**; generating the potential (e.g. on a workstation or the API server) does not need them.

Configuration through environment variables, read when LAMMPS runs:

| Variable | Default | Meaning |
|---|---|---|
| `AMORPHOUSPY_MACE_MODEL` | — | MACE model (`.model`) used when no `model_path` is given |
| `AMORPHOUSPY_MACE_LAMMPS_COMMAND` | `mpiexec -n {cores} lmp -k on g {gpus} -sf kk -pk kokkos newton on neigh half -in lmp.in` | LAMMPS command; `{cores}` = MPI ranks, `{gpus}` = GPUs |
| `AMORPHOUSPY_MACE_CACHE` | `$TMPDIR/amorphouspy-mace` | Cache for extracted models |

### Model extraction

symmetrix runs models extracted to `.json` for a fixed set of elements. `amorphouspy` does this automatically: right before LAMMPS starts, the runner extracts the model for the structure's elements (once per model and element set, cached) and links it into the run directory. Extracted models are large and extraction takes time (MACE-MP-0b3 medium: ~140 MB per element pair, i.e. 1.4 GB and ~40 s on 32 cores for four elements, 3.9 GB and ~100 s for seven), so the cache should be on fast local disk, not a network home directory. An already extracted `.json` can be passed as `model_path` instead.

---

## Supported Elements

MACE-MP-0 is trained on MPtrj, which covers **89 elements**: Z = 1–83 (H–Bi) and Z = 89–94 (Ac–Pu). Other models may cover fewer; extraction then fails for the missing elements.

---

## Usage

```python
from amorphouspy import get_structure_dict, get_ase_structure, generate_potential, melt_quench_simulation

structure_dict = get_structure_dict({"SiO2": 75, "Na2O": 15, "CaO": 10}, target_atoms=3000)
atoms = get_ase_structure(structure_dict)

# Model from $AMORPHOUSPY_MACE_MODEL where LAMMPS runs
potential = generate_potential(structure_dict, potential_type="mace")

# Explicit model (or an already extracted .json)
potential = generate_potential(structure_dict, potential_type="mace", model_path="/models/mace-mp-0b3-medium.model")

result = melt_quench_simulation(structure=atoms, potential=potential, server_kwargs={"cores": 1})
```

Precision: by default (`precision="auto"`) MD runs use the float32-mixed pair style (fp16 tensor-core GEMMs; about 2.8x faster than float64 and 1.35x faster than float32 on an A100) and minimizations and static runs (structure relaxation, the dynamical matrix of the harmonic VDOS) use float64. Elastic constants are computed from strained finite-temperature MD and therefore use the MD precision. In a melt-quench of a Na2O-SiO2-H2O glass, float32-mixed forces agreed with float64 to 0.03 meV/Å and the resulting density and g(r) matched float32. `generate_mace_potential(..., precision="float64")`, `"float32"` or `"float32-mixed"` fixes one precision for all runs. `"float32-mixed"` (GPU only) runs the GEMMs on fp16 tensor cores, about 1.3x faster than float32; it scales each GEMM over the whole system, so a single extremely close contact degrades all forces. The configuration uses `units metal`, `atom_style atomic`, `atom_modify map yes` (required by symmetrix) and `pair_coeff * * "<model>.json" <elements>`.

As in executorlib resource dicts, `server_kwargs["cores"]` is the number of MPI ranks and `server_kwargs["gpus_per_core"]` the GPUs per rank (default 1 for MACE). A single GPU is saturated from about 2000 atoms on, so automatic core selection keeps MACE on one GPU. On GPU runs, the frame-averaged structural analysis uses the CPUs available to the process instead of `cores`.

---

## Melt-Quench Protocol

MACE uses the same protocol as GRACE-FS (see [GRACE-FS](grace.md#melt-quench-protocol)): default melt temperature **3500 K**, default cooling rate **10 K/ps**.

---

## Limitations

- **GPU build required**: the conda-forge LAMMPS of the pixi environment has no symmetrix.
- **Short distances**: symmetrix stops with "a pair is closer than the model's r_min" (0.5 Å by default) if atoms collapse.
- **No per-atom virial**: the foundation pair styles do not compute per-atom stress (`compute stress/atom`).

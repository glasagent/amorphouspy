# Melt-Quench Simulation

The melt-quench workflow transforms a random initial atomic configuration into a realistic amorphous glass structure by simulating the glass formation process: melting at high temperature, equilibrating the liquid, and rapidly cooling (quenching) to below the glass transition temperature.

---

## Process Overview

```mermaid
graph TD
    A[Random structure] --> B[Pre-equilibration at melt temperature]
    B --> C[Equilibrate liquid]
    C --> D[Cool to glass temperature]
    D --> E[Final equilibration]
    E --> F[Quenched glass structure]
```

### Stages

1. **Pre-equilibration (stage 0)** — Langevin + `nve/limit` run at the melt temperature that removes atomic overlaps in the random configuration (optional; `pre_equilibrate=True` by default)
2. **Melt equilibration** — Equilibrate the liquid directly at the melt temperature (typically 3000–6000 K); there is no heating ramp
3. **Cooling** — Ramp temperature down to the target glass temperature (typically 300 K)
4. **Final equilibration** — Pressure release / anneal at the target temperature

---

## Basic Usage

### `melt_quench_simulation(structure, potential, ...)`

```python
from amorphouspy import melt_quench_simulation

result = melt_quench_simulation(
    structure=atoms,
    potential=potential,
    temperature_high=5000.0,  # Melt temperature (K)
    temperature_low=300.0,    # Quench target (K)
    cooling_rate=1e12,        # K/s
    timestep=1.0,             # fs
    # equilibration_steps=10_000,  # Override fixed stages (None → protocol defaults)
    thermostat="nose_hoover",
)

glass = result["structure"]     # Quenched ASE Atoms
```

**Parameters:**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `structure` | `Atoms` | — | Initial structure (from `get_ase_structure()`) |
| `potential` | `DataFrame` | — | Potential configuration (from `generate_potential()`) |
| `temperature_high` | `float` | — | Maximum (melting) temperature in K |
| `temperature_low` | `float` | — | Final (glass) temperature in K |
| `cooling_rate` | `float \| None` | `None` | Cooling rate in K/s; `None` uses the protocol default (`1e13` for GRACE and MACE, `1e12` otherwise) |
| `equilibration_steps` | `int \| None` | `None` | Override for the fixed equilibration stages inside the protocol (for GRACE, only the NPT holds). If `None`, each protocol uses its own production defaults. |
| `timestep` | `float` | `1.0` | MD timestep in femtoseconds |
| `thermostat` | `str` | — (required) | `"nose_hoover"` or `"langevin"`; applies to every protocol stage after stage 0. Whether a stage runs NVT or NPT is fixed by the protocol |
| `pre_equilibrate` | `bool` | `True` | Run the 10,000-step Langevin + `nve/limit` stage 0 at `temperature_high`. Needed for randomly placed structures; set `False` when the starting structure is already equilibrated (its history entry is then `None`). |
| `pre_equilibration_seed` | `int` | `48279` | Seed of the Langevin random forces in stage 0. Independent of `seed`, which sets the velocities of the melt stage; give each replica its own value. |

**Returns:** A dictionary with:

| Key | Type | Description |
|---|---|---|
| `"structure"` | `Atoms` | Final quenched glass structure |
| `"result"` | `list` | Thermodynamic history across all stages |

---

## Potential-Specific Protocols

Each interatomic potential has an optimized multi-stage protocol that has been validated to produce high-quality glass structures.

The potential-specific protocol is selected automatically by `melt_quench_simulation` based on the potential name. The Du/Teter variants use `du_teter` and `du_teter_dbx_generalized`; previously generated potentials named `Du/Teter` remain supported. Pass the potential DataFrame and the correct protocol runs:

For Du/Teter potentials, both the DataFrame's `Name` and `Model` record the selected
variant. Both variants use the same melt-quench protocol.

```python
from amorphouspy import melt_quench_simulation

result = melt_quench_simulation(
    structure=atoms,
    potential=potential,  # potential name determines the protocol (pmmcs, bjp, shik, bmp-*, du_teter, yang2026, grace, mace)
    thermostat="nose_hoover",
)
```

### PMMCS Protocol

NVT-based protocol with long equilibration holds. The Du/Teter protocol uses the same stage sequence (with a default melt temperature of 5000 K):

| Stage | Temperature range | Ensemble | Duration |
|---|---|---|---|
| 0. Pre-equilibration | T_high | Langevin + `nve/limit` | 10,000 steps (skipped when `pre_equilibrate=False`) |
| 1. Melt equilibration | T_high | NVT | 1,000,000 steps |
| 2. Cool | T_high → T_low | NVT | Variable (cooling rate) |
| 3. Pressure release | T_low | NPT (P=0) | 1,000,000 steps |

### BJP Protocol

NPT protocol optimised for CAS glasses with pressure control throughout:

| Stage | Temperature range | Ensemble | Duration |
|---|---|---|---|
| 0. Pre-equilibration | T_high | Langevin + `nve/limit` | 10,000 steps (skipped when `pre_equilibrate=False`) |
| 1. Melt equilibration | T_high | NPT (P=0) | 100,000 steps |
| 2. Cool | T_high → T_low | NPT (P=0) | Variable (cooling rate) |
| 3. Pressure release | T_low | NPT (P=0) | 100,000 steps |

### BMP Protocol

NVT-based protocol for multi-component glasses with explicit three-body interactions. Applies to both `bmp-harmonic` and `bmp-screened-harmonic` — the variants differ only in their potential parameters, not in the MD protocol.

| Stage | Temperature range | Ensemble | Duration |
|---|---|---|---|
| 0. Pre-equilibration | T_high | Langevin + `nve/limit` | 10,000 steps (skipped when `pre_equilibrate=False`) |
| 1. Melt equilibration | T_high | NVT | 1,000,000 steps |
| 2. Cool | T_high → T_low | NVT | Variable (cooling rate) |
| 3. Pressure release | T_low | NPT (P=0) | 1,000,000 steps |

The default melt temperature for BMP is **4000 K**. All stages run in NVT or NPT — no pressure ramp is required because the Morse + Buckingham form is less steep than the SHIK $r^{-24}$ term.

### SHIK Protocol

Adds an NPT hold at 0.1 GPa and a pressure ramp during cooling to handle the steep $r^{-24}$ repulsion:

| Stage | Temperature range | Ensemble | Duration |
|---|---|---|---|
| 0. Pre-equilibration | T_high | Langevin + `nve/limit` | 10,000 steps (skipped when `pre_equilibrate=False`) |
| 1. Melt equilibration | T_high | NVT | 100,000 / timestep steps (~100 ps) |
| 2. NPT equilibration | T_high | NPT (P=0.1 GPa) | 700,000 / timestep steps (~700 ps) |
| 3. Cool | T_high → T_low | NPT (P=0.1→0 GPa) | Variable (cooling rate) |
| 4. Anneal | T_low | NPT (P=0) | 100,000 / timestep steps (~100 ps) |

The pressure ramp in stage 3 (`iso 0.1 → 0.0 GPa`) helps the system densify correctly during cooling, following the published SHIK melt-quench recipe.

### Yang2026 Protocol

NPT-based protocol from Yang et al., *J. Non-Cryst. Solids* **684**, 124104 (2026), with a high-pressure densification hold:

| Stage | Temperature range | Ensemble | Duration |
|---|---|---|---|
| 0. Pre-equilibration | T_high | Langevin + `nve/limit` | 10,000 steps (skipped when `pre_equilibrate=False`) |
| 1. Equilibration | 300 K | NVT | ~20 ps |
| 2. Equilibration | 300 K | NPT (P=0) | ~20 ps |
| 3. High-pressure melt | T_high | NPT (P=20,000 atm) | ~100 ps |
| 4. Melt at ambient P | T_high | NPT (P=0) | ~100 ps |
| 5. Cool | T_high → 300 K | NPT (P=0) | Variable (cooling rate) |
| 6. Final equilibration | 300 K | NPT (P=0) | ~100 ps |

### GRACE Protocol

Protocol for the GRACE-FS and MACE machine-learned potentials, with a default melt temperature of **3500 K** and a default cooling rate of **10 K/ps**:

| Stage | Temperature range | Ensemble | Duration |
|---|---|---|---|
| 0. Pre-equilibration | T_high | Langevin + `nve/limit` | 10,000 steps (skipped when `pre_equilibrate=False`) |
| 1. Melt equilibration | T_high | NVT | 10,000 / timestep steps (~10 ps, fixed) |
| 2. Melt equilibration | T_high | NPT (P=0) | 50,000 / timestep steps (~50 ps) |
| 3. Cool | T_high → T_low | NPT (P=0) | Variable (cooling rate) |
| 4. Anneal | T_low | NPT (P=0) | 100,000 / timestep steps (~100 ps) |
| 5. Final equilibration | T_low | NVT | 10,000 / timestep steps (~10 ps, fixed) |

`equilibration_steps` replaces only stages 2 and 4. For independent per-stage durations, chain `md_simulation` calls (see the GRACE tutorial notebook).

### Stage 0 and the returned history

No protocol has a heating ramp: stage 0 relaxes the random structure with a Langevin + `nve/limit` run at `temperature_high`, and the following stage equilibrates the liquid directly at the melt temperature. Stage 0 is its own protocol stage, so it appears as the first entry of the returned history; when skipped (`pre_equilibrate=False`), its entry is `None` so stage indices stay stable.

> **Override:** Pass `equilibration_steps=N` to `melt_quench_simulation` (or the API's `simulation.equilibration_steps`) to replace all fixed-duration stages with `N` steps (for GRACE, only the NPT holds). This is useful for fast CI tests or exploratory runs without changing production defaults.

---

## Cooling Rate Effects

The cooling rate is a critical parameter in MD glass simulations:

| Cooling rate (K/s) | MD equivalent | Notes |
|---|---|---|
| $10^{14}$ | Very fast | Highest fictive T, lowest density |
| $10^{13}$ | Fast | Standard rapid quench |
| $10^{12}$ | Moderate | Better structures, longer computation |
| $10^{11}$ | Slow | Closer to experimental, very expensive |
| $10^{0}$ (experiment) | Not accessible | MD cannot reach experimental rates |

> **Tip:** For production studies, use cooling rates of $10^{12}$–$10^{13}$ K/s. Slower rates give more realistic structures but the computational cost scales linearly. Generate multiple independent samples to assess statistical uncertainty.

The fictive temperature of the quenched glass is fitted from the cooling stage and returned by `run_melt_quench` as `fictive_temperature`; see [Fictive Temperature](../analysis/fictive_temperature.md).

---

## Quasi-Slow Quenching (QSQ)

QSQ (Urata, *J. Chem. Phys.* **151**, 224502 (2019)) gives more stable glasses at the same MD cooling rate. It replaces the linear cooling ramp of any protocol by a staircase. One cycle per temperature step (1 K by default) runs:

1. NVT-MD at the cycle temperature (Nosé–Hoover);
2. a conjugate-gradient energy minimisation with isotropic `fix box/relax` at 0.1 MPa (velocities are kept).

The minimisation relaxes the box against the virial pressure only, so the following NVT-MD runs under a compressive stress that grows with temperature. This stress biases the system towards deeper minima of the energy landscape. In the paper, at the same cooling rate, the potential energy matched NPT quenches 3–10× slower, the density matched quenches up to $10^4$× slower, and $T_g$ dropped by about 290 K on average over 13 oxide glasses. The Si, B and P network was essentially unchanged, but Al coordination rose (more 5-fold Al) in Al-rich glasses.

```python
from amorphouspy import QSQSettings, melt_quench_simulation

result = melt_quench_simulation(
    structure, potential, cooling_rate=1e12, thermostat="nose_hoover",
    qsq=QSQSettings(temperature_start=2500.0),
)
```

- **Cooling rate:** the MD steps per cycle are chosen so that the MD-only cooling rate equals `cooling_rate` (1000 steps per 1 K cycle at $10^{12}$ K/s and 1 fs). The minimisations come on top and roughly double the cost of the cooling stage; `max_iterations` caps each minimisation.
- **Start temperature:** QSQ only matters around and below the fictive temperature. With `temperature_start` the range above it is cooled by the protocol's normal ramp; `None` applies QSQ from the melt temperature.
- **Thermostat:** QSQ cycles always use Nosé–Hoover NVT; the paper found NPT cycles ineffective.
- **Momentum:** the centre-of-mass momentum is removed after every minimisation. Without this, the thermostat drives the system into centre-of-mass drift ("flying ice cube"): in tests, the atoms nearly stopped vibrating after a few dozen cycles while the reported temperature stayed high.
- **Inherent structures:** the thermo output of a QSQ stage interleaves MD and minimiser rows. The stage output therefore also carries the minimised (inherent-structure) energy and volume of every cycle, `inherent_temperature`, `inherent_energy_pot` and `inherent_volume`. Below the fictive temperature the inherent-structure energy is frozen, above it it decreases on cooling, so its kink is a clean basis for a fictive-temperature fit; the raw cooling curve is not.
- **API:** set `simulation.quench_mode = "qsq"` and optionally `simulation.qsq_temperature_start`.

The whole cycle loop runs in a single LAMMPS call (`variable loop` / `jump SELF`), so there is no per-cycle startup overhead.

---

## Tips

- **System size**: 3000–10,000 atoms is adequate for most structural properties. Use larger systems (~100,000 atoms) for ring statistics and long-range correlations.
- **Multiple samples**: Generate 3–5 independent glasses per composition using different random seeds for statistical averaging.
- **Density validation**: Compare the final glass density to the Fluegel model prediction or experimental values.
- **Structure inspection**: Always visualize the quenched structure (e.g., with ASE's `view()`) to catch obvious issues like phase separation or incomplete mixing.

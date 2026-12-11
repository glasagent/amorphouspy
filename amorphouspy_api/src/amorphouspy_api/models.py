"""Pydantic models for the amorphouspy API.

Defines request/response schemas for the ``/jobs`` and ``/glasses`` endpoints.
"""

from datetime import datetime
from enum import StrEnum
from io import StringIO
from typing import Annotated, Any, Literal, cast

from amorphouspy.lammps.potentials.potential import POTENTIAL_PREFERENCE
from ase import Atoms
from ase.io import read, write
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    PlainSerializer,
    PlainValidator,
    RootModel,
    Tag,
    WithJsonSchema,
    model_validator,
)

from amorphouspy import DsfConfig, EwaldConfig, PppmConfig, WolfConfig
from amorphouspy_api.config import API_BASE_URL


class MeltQuenchTrajectoryStorageMode(StrEnum):
    """Storage modes for persisted simulation history of the melt-quench workflow, applied per stage."""

    ALL_FRAMES_ALL_DATA = "all_frames_all_data"
    ALL_FRAMES_DROP_VELOCITIES_AND_FORCES = "all_frames_drop_velocities_and_forces"
    LAST_FRAME_ALL_DATA = "last_frame_all_data"
    LAST_FRAME_DROP_VELOCITIES_AND_FORCES = "last_frame_drop_velocities_and_forces"


class StructuralAnalysisTrajectoryStorageMode(StrEnum):
    """Storage modes for persisted sampling history of the structural-analysis workflow."""

    NO_DUMP_DATA = "no_dump_data"
    ALL_FRAMES_ALL_DATA = "all_frames_all_data"
    ALL_FRAMES_DROP_VELOCITIES_AND_FORCES = "all_frames_drop_velocities_and_forces"
    LAST_FRAME_ALL_DATA = "last_frame_all_data"
    LAST_FRAME_DROP_VELOCITIES_AND_FORCES = "last_frame_drop_velocities_and_forces"


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


def _fmt_value(v: float) -> str:
    rounded = round(v, 2)
    if rounded == int(rounded):
        return str(int(rounded))
    return f"{rounded:g}"


class Composition(RootModel[dict[str, float]]):
    """Oxide glass composition (mol%).

    Accepts and serialises as a plain ``dict[str, float]``.
    Values represent mol% and will be rescaled to sum to 100% where needed.

    Examples:
        >>> c = Composition({"Na2O": 15, "SiO2": 70, "CaO": 15})
    >>> c.canonical
    'CaO 15 - Na2O 15 - SiO2 70'
    """

    # Open WebUI / OpenAI function-calling requires all "object" schemas to
    # include a "properties" key.  RootModel[dict[...]] emits only
    # additionalProperties; adding an empty properties object satisfies the
    # validator without changing semantics.
    model_config = ConfigDict(json_schema_extra={"properties": {}})

    @property
    def canonical(self) -> str:
        """Canonical string for DB storage and exact-match comparison.

        Components sorted alphabetically; values rounded to 2 dp,
        trailing zeros stripped.
        """
        components = sorted(self.root.items())
        return " - ".join(f"{oxide} {_fmt_value(val)}" for oxide, val in components)

    @classmethod
    def from_canonical(cls, canonical: str) -> "Composition":
        """Construct from a canonical DB string.

        >>> Composition.from_canonical("CaO 15 - Na2O 15 - SiO2 70")
        Composition({'CaO': 15.0, 'Na2O': 15.0, 'SiO2': 70.0})
        """
        result: dict[str, float] = {}
        for part in canonical.split(" - "):
            token = part.strip()
            if not token:
                continue
            oxide, value_str = token.rsplit(" ", 1)
            result[oxide] = float(value_str)
        return cls(result)


# ---------------------------------------------------------------------------
# ASE Atoms serialisation helpers (used by database & visualization)
# ---------------------------------------------------------------------------


def serialize_atoms(atoms: Atoms) -> str:
    """Serialize ASE Atoms to JSON string."""
    buf = StringIO()
    write(buf, atoms, format="json")
    return buf.getvalue()


def validate_atoms(v: Atoms | dict | str | None) -> Atoms | None:
    """Validate and convert input to ASE Atoms object."""
    if v is None:
        return None
    if isinstance(v, Atoms):
        return v
    if isinstance(v, dict):
        try:
            return Atoms(**v)
        except Exception as e:
            msg = f"Could not reconstruct Atoms from dict: {e}"
            raise ValueError(msg) from e
    if isinstance(v, str):
        try:
            result = read(StringIO(v), format="json")
            if isinstance(result, list):
                return cast("Atoms", result[-1])
            return result
        except Exception as e:
            msg = f"Could not parse Atoms from string: {e}"
            raise ValueError(msg) from e
    msg = f"Expected ASE Atoms, dict, str, or None — got {type(v)}"
    raise TypeError(msg)


AtomsType = Annotated[
    Atoms | None,
    PlainValidator(validate_atoms),
    PlainSerializer(serialize_atoms, return_type=str, when_used="unless-none"),
]


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


def validate_potential(value: str) -> str:
    """Validate that *value* is one of the registered core potentials."""
    if value not in POTENTIAL_PREFERENCE:
        msg = f"Unsupported potential: {value}"
        raise ValueError(msg)
    return value


type Potential = Annotated[
    str,
    AfterValidator(validate_potential),
    WithJsonSchema({"type": "string", "enum": list(POTENTIAL_PREFERENCE), "title": "Potential"}),
]


class LongRangeMethod(StrEnum):
    """Coulomb solver method."""

    dsf = "dsf"
    wolf = "wolf"
    pppm = "pppm"
    ewald = "ewald"


class StepStatus(StrEnum):
    """Status of an individual pipeline step."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobStatus(StrEnum):
    """Overall status of a simulation job."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RerunMode(StrEnum):
    """Controls how executorlib cache is handled on submission."""

    FAILED = "failed"
    """Delete only failed step outputs and re-run them; preserve successful results."""

    ALL = "all"
    """Delete *all* cached outputs and re-run every step from scratch."""


# ---------------------------------------------------------------------------
# Analysis configurations (discriminated union)
# ---------------------------------------------------------------------------


class StructureAnalysis(BaseModel):
    """Configuration for structural analysis (RDF, coordination, bond angles).

    Structural analysis is a separate step after melt-quench. When
    ``n_averaging_frames > 1``, an additional NVT sampling run is launched on
    the final quenched structure and the requested observables are averaged
    over those frames.
    """

    type: Literal["structure_characterization"] = "structure_characterization"
    rdf_cutoff: float = Field(default=10.0, description="RDF cutoff in Å")
    bin_width: float = Field(default=0.02, description="RDF bin width in Å")
    n_averaging_frames: int = Field(
        default=100,
        ge=1,
        description="Number of frames to collect in the separate post-quench NVT sampling run; 1 analyzes only the final quenched structure without extra MD",
    )
    n_jobs: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Number of worker processes for frame-averaged structural post-processing. "
            "If omitted, it is auto-selected from roughly half of the resolved "
            "LAMMPS core count and capped by n_averaging_frames + 1 "
            "(+1 accounts for frame 0)."
        ),
    )


class ViscosityAnalysis(BaseModel):
    """Configuration for viscosity analysis (Green-Kubo).

    Viscosity is computed by running additional MD production runs at each
    requested temperature.  The melt-quench structure is sequentially cooled
    from high to low temperature, and at each step a Green-Kubo viscosity
    calculation is performed.
    """

    type: Literal["viscosity"] = "viscosity"
    temperatures: list[float] = Field(default=[1500, 2000, 2500], description="Simulation temperatures in K")
    timestep: float | None = Field(
        default=None,
        description="MD timestep in fs for the viscosity production run; None = 0.5 fs if the composition contains H, else 1.0 fs",
    )
    n_timesteps: int = Field(
        default=10_000_000,
        description="MD steps per production run",
    )
    n_dump: int | None = Field(default=None, description="Dump output frequency in steps")
    n_print_thermo: int | None = Field(default=1, description="Thermodynamic output frequency in steps")
    max_lag: int | None = Field(
        default=1_000_000,
        description="Maximum correlation lag (steps) for Green-Kubo post-processing; None uses full trajectory",
    )


class ElasticAnalysis(BaseModel):
    """Configuration for elastic moduli analysis (stress-strain finite differences).

    Calculates the full Cij stiffness tensor via central differences and
    derives isotropic moduli (B, G, E, nu) using Voigt-Reuss-Hill averaging.
    """

    type: Literal["elastic"] = "elastic"
    temperature: float = Field(default=300.0, description="Simulation temperature in K")
    pressure: float | None = Field(default=None, description="Pressure in GPa; None = NVT")
    timestep: float | None = Field(
        default=None, description="MD timestep in fs; None = 0.5 fs if the composition contains H, else 1.0 fs"
    )
    equilibration_steps: int = Field(default=1_000_000, description="Equilibration MD steps")
    production_steps: int = Field(default=10_000, description="Production MD steps per strain direction")
    n_dump: int | None = Field(default=None, description="Dump output frequency")
    n_print_thermo: int | None = Field(default=1, description="Thermodynamic output frequency")
    strain: float = Field(default=1e-3, description="Strain magnitude for finite differences")


class VdosAnalysis(BaseModel):
    """Configuration for the vibrational density of states (VDOS) from MD.

    Thermalises the quenched glass at constant volume, then runs consecutive
    NVE blocks and computes the VDOS from the velocity autocorrelation
    function, in total and per atom group (element, oxygen class, Qⁿ), with
    block standard errors. From the Hann-windowed total VDOS it derives the
    reduced VDOS g(nu)/nu^2 (boson peak) and the harmonic vibrational
    thermodynamics, and, for potentials with fixed charges, the infrared
    dielectric response.
    """

    type: Literal["vdos"] = "vdos"
    temperature: float = Field(default=300.0, gt=0, description="Simulation temperature in K")
    timestep: float | None = Field(
        default=None, description="MD timestep in fs; None = 0.5 fs if the composition contains H, else 1.0 fs"
    )
    thermostat: Literal["nose_hoover", "langevin"] = Field(
        default="nose_hoover", description="Thermostat of the NVT equilibration stage"
    )
    equilibration_steps: int = Field(default=100_000, ge=0, description="NVT equilibration steps before production")
    production_ps: float = Field(default=200.0, gt=0, description="Total NVE production in ps; a multiple of block_ps")
    block_ps: float = Field(
        default=10.0, gt=0, description="Length of one NVE block in ps; sets the frequency resolution 1/block_ps THz"
    )
    dump_every: int = Field(
        default=5,
        ge=1,
        description="Velocity sampling interval in MD steps; the Nyquist frequency is 1/(2 · timestep · dump_every)",
    )
    boson_peak_range_thz: tuple[float, float] = Field(
        default=(0.5, 5.0), description="Frequency range in THz searched for the boson peak of g(nu)/nu^2"
    )
    thermo_temperatures: list[float] = Field(
        default_factory=lambda: [float(t) for t in range(0, 1525, 25)],
        description="Temperatures in K for the harmonic vibrational thermodynamics (Cv, S, U, F)",
    )
    infrared: bool | None = Field(
        default=None,
        description=(
            "Compute the infrared dielectric response from the charge current; "
            "None = only if the potential defines fixed charges"
        ),
    )
    eps_inf: float = Field(
        default=1.0, gt=0, description="High-frequency dielectric constant ε∞ of the infrared response"
    )
    seed: int = Field(default=12345, ge=0, description="Random seed for the initial velocities")

    @model_validator(mode="after")
    def validate_blocks(self) -> "VdosAnalysis":
        """Check that the production is a whole number of blocks and the peak range is ordered."""
        n_blocks = self.production_ps / self.block_ps
        if abs(n_blocks - round(n_blocks)) > 1e-9 or round(n_blocks) < 1:
            msg = f"production_ps ({self.production_ps}) must be a positive multiple of block_ps ({self.block_ps})"
            raise ValueError(msg)
        low, high = self.boson_peak_range_thz
        if not 0 <= low < high:
            msg = f"boson_peak_range_thz must satisfy 0 <= low < high, got {self.boson_peak_range_thz}"
            raise ValueError(msg)
        return self


class _CTEBase(BaseModel):
    """Shared CTE simulation parameters."""

    type: Literal["cte"] = "cte"
    pressure: float = Field(default=1e-4, description="Pressure in GPa (default ≈ 1 bar)")
    timestep: float | None = Field(
        default=None, description="MD timestep in fs; None = 0.5 fs if the composition contains H, else 1.0 fs"
    )
    equilibration_steps: int = Field(default=100_000, description="Equilibration steps")
    production_steps: int = Field(default=200_000, description="Production steps per run")


class CTEFluctuations(_CTEBase):
    """CTE via enthalpy-volume fluctuations at a single temperature.

    Iteratively runs production MD until convergence criteria are met,
    returning CTE values with uncertainty estimates.
    """

    method: Literal["fluctuations"] = "fluctuations"
    temperature: float = Field(default=300.0, description="Simulation temperature in K")
    min_production_runs: int = Field(
        default=2,
        ge=2,
        description="Minimum production runs before convergence check",
    )
    max_production_runs: int = Field(
        default=25,
        ge=3,
        description="Maximum production runs",
    )
    cte_uncertainty_criterion: float = Field(
        default=1e-6,
        description="Convergence criterion for linear CTE uncertainty in 1/K",
    )


class CTETemperatureScan(_CTEBase):
    """CTE via NPT production runs at multiple temperatures.

    Returns raw volume / box-length data at each temperature for
    user-side CTE fitting (e.g. linear or polynomial V-T fit).
    """

    method: Literal["temperature_scan"] = "temperature_scan"
    temperatures: list[float] = Field(
        default=[300, 400, 500, 600],
        description="Temperatures in K",
    )


CTEAnalysis = Annotated[
    CTEFluctuations | CTETemperatureScan,
    Field(discriminator="method"),
]


def _analysis_tag(v: dict[str, Any] | BaseModel) -> str:
    """Return a unique tag for each Analysis variant.

    Most types are identified by their ``type`` field alone.  CTE variants
    share ``type="cte"`` and are further distinguished by ``method``.
    """
    if isinstance(v, dict):
        t = str(v.get("type", ""))
        if t == "cte":
            return f"cte_{v.get('method', 'fluctuations')}"
        return t
    t = getattr(v, "type", "")
    if t == "cte":
        return f"cte_{getattr(v, 'method', 'fluctuations')}"
    return t


Analysis = Annotated[
    Annotated[StructureAnalysis, Tag("structure_characterization")]
    | Annotated[ViscosityAnalysis, Tag("viscosity")]
    | Annotated[ElasticAnalysis, Tag("elastic")]
    | Annotated[VdosAnalysis, Tag("vdos")]
    | Annotated[CTEFluctuations, Tag("cte_fluctuations")]
    | Annotated[CTETemperatureScan, Tag("cte_temperature_scan")],
    Discriminator(_analysis_tag),
]


# ---------------------------------------------------------------------------
# Viscosity result data (stored inside result_data["viscosity"])
# ---------------------------------------------------------------------------


class ViscosityResultData(BaseModel):
    """Result of a multi-temperature viscosity analysis."""

    temperatures: list[float] = Field(..., description="Simulation temperatures (K)")
    viscosities: list[float] = Field(..., description="Viscosities at each temperature (Pa·s)")
    max_lag: list[float] = Field(..., description="Max cutoff correlation time per temperature (ps)")
    simulation_steps: list[int] = Field(..., description="MD steps per temperature")
    lag_times_ps: list[list[float]] = Field(
        default_factory=list, description="Downsampled lag time arrays per temperature (ps)"
    )
    viscosity_integral: list[list[float]] = Field(
        default_factory=list,
        description="Cumulative viscosity integral per temperature (Pa·s)",
    )


# ---------------------------------------------------------------------------
# Simulation parameters
# ---------------------------------------------------------------------------


class MeltQuenchParams(BaseModel):
    """Parameters for the melt-quench MD simulation."""

    melt_temperature: float | None = Field(
        default=None,
        description="Melt temperature in K; None = protocol default",
    )
    quench_rate: float | None = Field(
        default=None,
        description="Quench rate in K/s; None = protocol default (1e13 for grace and mace, 1e12 otherwise)",
    )
    n_atoms: int = Field(default=6000, description="Number of atoms")
    cores: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Number of MPI cores per LAMMPS simulation. If omitted, the server "
            "auto-selects based on the potential's minimum atoms-per-core, "
            "capped at LAMMPS_MAX_CORES. The resolved value is recorded in the "
            "job settings."
        ),
    )
    timestep: float | None = Field(
        default=None, description="MD timestep in fs; None = 0.5 fs if the composition contains H, else 1.0 fs"
    )
    n_dump: int | None = Field(
        default=None,
        description="Sampling interval for structure dumping expressed in MD steps; If None defaults to the final step only.",
    )
    n_print_thermo: int | None = Field(
        default=100,
        description="Output interval for thermodynamic data in MD steps; None uses trajectory dump frequency.",
    )
    melt_quench_trajectory_storage_mode: MeltQuenchTrajectoryStorageMode = Field(
        default=MeltQuenchTrajectoryStorageMode.LAST_FRAME_ALL_DATA,
        description=(
            "Controls how melt-quench simulation_history is persisted: "
            "for the melt-quench workflow, the selected mode is applied independently to each "
            "stage entry in the stage-wise simulation_history list; "
            "'all_frames_all_data' keeps full trajectories; "
            "'all_frames_drop_velocities_and_forces' removes per-frame 'forces' and 'velocities'; "
            "'last_frame_all_data' reduces these keys to their final entry per stage when present: "
            "natoms, cells, indices, forces, velocities, unwrapped_positions, positions; "
            "'last_frame_drop_velocities_and_forces' first removes per-frame 'forces' and 'velocities', then applies the same per-stage key reduction."
        ),
    )
    structural_analysis_trajectory_storage_mode: StructuralAnalysisTrajectoryStorageMode = Field(
        default=StructuralAnalysisTrajectoryStorageMode.LAST_FRAME_ALL_DATA,
        description=(
            "Controls how structural-analysis NVT sampling_history is persisted when n_averaging_frames > 1: "
            "'no_dump_data' stores no dump-related sampling_history at all; "
            "'all_frames_all_data' keeps full trajectories; "
            "'all_frames_drop_velocities_and_forces' removes per-frame 'forces' and 'velocities'; "
            "'last_frame_all_data' reduces these keys to their final entry per stage when present: "
            "natoms, cells, indices, forces, velocities, unwrapped_positions, positions; "
            "'last_frame_drop_velocities_and_forces' first removes per-frame 'forces' and 'velocities', then applies the same per-stage key reduction."
        ),
    )
    equilibration_steps: int | None = Field(
        default=None,
        description="Equilibration steps override; None = protocol default",
    )
    target_density: float | None = Field(
        default=None,
        description="Target density in g/cm³ for initial structure generation. If None, estimated from Fluegel's empirical model.",
    )
    structure_seed: int = Field(
        default=42,
        ge=0,
        le=2**32 - 1,
        description="Random seed for initial structure generation",
    )
    quench_mode: Literal["linear", "qsq"] = Field(
        default="linear",
        description=(
            "Cooling scheme of the melt-quench. 'linear' (default) ramps the temperature linearly. "
            "'qsq' uses quasi-slow quenching (Urata, J. Chem. Phys. 151, 224502 (2019)): every 1 K it runs NVT-MD "
            "followed by an energy minimisation with box relaxation, which gives more stable, denser glasses at the "
            "same MD cooling rate at roughly twice the cost of the cooling stage."
        ),
    )
    qsq_temperature_start: float | None = Field(
        default=None,
        gt=0,
        description=(
            "With quench_mode='qsq': temperature in K at which QSQ starts; above it the protocol cools linearly. "
            "None applies QSQ from the melt temperature. Choose it moderately above the expected fictive "
            "temperature to save cost."
        ),
    )


# ---------------------------------------------------------------------------
# Potential configuration
# ---------------------------------------------------------------------------


class PotentialConfig(BaseModel):
    """Potential-specific configuration parameters."""

    use_three_body: bool = Field(
        default=False,
        description=(
            "For du_teter potential: include Stillinger-Weber three-body terms "
            "for O-P-O / P-O-P interactions (requires P in composition). "
            "No effect for other potentials."
        ),
    )


# ---------------------------------------------------------------------------
# Electrostatics settings
# ---------------------------------------------------------------------------


class ElectrostaticsParams(BaseModel):
    """Coulomb solver and cutoff settings for LAMMPS potentials."""

    method: LongRangeMethod = Field(default=LongRangeMethod.dsf, description="Coulomb solver")
    long_range_cutoff: float | None = Field(default=None, description="Coulomb cutoff in Å")
    alpha: float | None = Field(default=None, description="Damping parameter (Å⁻¹) for DSF/Wolf")
    kspace_accuracy: float = Field(default=1e-5, description="Relative accuracy for PPPM/Ewald")

    def to_electrostatics_config(self):
        """Convert to the appropriate ``InteractionConfig`` subclass for the core library."""
        return {
            LongRangeMethod.dsf: lambda: DsfConfig(long_range_cutoff=self.long_range_cutoff, alpha=self.alpha),
            LongRangeMethod.wolf: lambda: WolfConfig(long_range_cutoff=self.long_range_cutoff, alpha=self.alpha),
            LongRangeMethod.pppm: lambda: PppmConfig(
                long_range_cutoff=self.long_range_cutoff, kspace_accuracy=self.kspace_accuracy
            ),
            LongRangeMethod.ewald: lambda: EwaldConfig(
                long_range_cutoff=self.long_range_cutoff, kspace_accuracy=self.kspace_accuracy
            ),
        }[self.method]()


# ---------------------------------------------------------------------------
# Job submission / response
# ---------------------------------------------------------------------------


class JobSubmission(BaseModel):
    """Request body for ``POST /jobs``."""

    composition: Composition = Field(
        ...,
        description="Oxide glass composition as {oxide: mol%}, rescaled to 100%",
    )
    potential: Potential = Field(default="pmmcs")
    potential_config: PotentialConfig = Field(
        default_factory=PotentialConfig,
        description="Potential-specific configuration options.",
    )
    simulation: MeltQuenchParams = Field(default_factory=MeltQuenchParams)
    analyses: list[Analysis] = Field(  # type: ignore[ty:invalid-assignment]
        default_factory=lambda: [
            StructureAnalysis(),
            ViscosityAnalysis(),
            CTEFluctuations(),
            ElasticAnalysis(),
            VdosAnalysis(),
        ],
        description="Analyses to run; defaults to all available",
    )
    electrostatics: ElectrostaticsParams = Field(
        default_factory=ElectrostaticsParams,
        description="Coulomb solver and cutoff settings. Defaults to DSF with potential-specific parameters.",
    )
    tags: list[str] = Field(
        default_factory=list,
        description=("User-defined tags for labelling or grouping jobs (e.g. project names, batch identifiers)."),
    )

    @model_validator(mode="after")
    def validate_potential_config(self) -> "JobSubmission":
        """Validate that potential_config options are compatible with the selected potential."""
        if self.potential_config.use_three_body:
            if self.potential not in ("du_teter", "du_teter_dbx_generalized"):
                msg = f"use_three_body is only supported for du_teter potential, got '{self.potential}'"
                raise ValueError(msg)
            if "P2O5" not in self.composition.root:
                msg = "use_three_body requires P (phosphorus) in the composition"
                raise ValueError(msg)
        return self


def _job_urls(job_id: str) -> dict[str, str]:
    """Build user-facing URLs for a job.

    Uses the ``API_BASE_URL`` environment variable.  When unset the URLs
    will contain relative paths only (empty base).
    """
    base = API_BASE_URL.rstrip("/")
    return {
        "status": f"{base}/jobs/{job_id}",
        "results": f"{base}/jobs/{job_id}/results",
        "visualization": f"{base}/jobs/{job_id}/visualize",
        "structure": f"{base}/jobs/{job_id}/structure",
    }


class JobCreatedResponse(BaseModel):
    """Response for ``POST /jobs``."""

    id: str = Field(..., description="Job identifier")
    status: JobStatus = Field(default=JobStatus.PENDING)
    composition: Composition
    potential: Potential
    tags: list[str] = Field(default_factory=list)
    created_at: str
    errors: dict[str, str] = Field(
        default_factory=dict,
        description="Non-empty when the job has recorded errors; maps step/category to error message.",
    )
    urls: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Useful URLs for this job: 'status' to poll progress, "
            "'results' for analysis data, 'visualization' for an interactive "
            "HTML dashboard, 'structure' to download the quenched structure."
        ),
    )


class JobProgress(BaseModel):
    """Per-step progress for ``GET /jobs/{id}``."""

    structure_generation: StepStatus = StepStatus.PENDING
    melt_quench: StepStatus = StepStatus.PENDING
    analyses: dict[str, StepStatus] = Field(
        default_factory=dict,
        description="Progress of each analysis (structure_characterization, viscosity, cte, elastic, vdos, …)",
    )


class JobStatusResponse(BaseModel):
    """Response for ``GET /jobs/{id}``."""

    id: str
    status: JobStatus
    composition: Composition
    potential: Potential
    tags: list[str] = Field(default_factory=list)
    progress: JobProgress
    errors: dict[str, str] = Field(default_factory=dict)
    created_at: str
    completed_at: str | None = None
    urls: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Useful URLs for this job: 'status' to poll progress, "
            "'results' for analysis data, 'visualization' for an interactive "
            "HTML dashboard, 'structure' to download the quenched structure."
        ),
    )


class JobSettingsResponse(BaseModel):
    """Response for ``GET /jobs/{id}/settings``."""

    job_id: str
    settings: dict = Field(
        ...,
        description="Original submission parameters (composition, potential, simulation, analyses, electrostatics, tags).",
    )


class JobResultsResponse(BaseModel):
    """Response for ``GET /jobs/{id}/results``."""

    job_id: str
    composition: Composition
    analyses: dict[str, dict] = Field(
        default_factory=dict,
        description="Results keyed by analysis type (structure_characterization, viscosity, cte, elastic, vdos, …)",
    )
    visualization_url: str = Field(
        default="",
        description="URL for an interactive HTML visualization dashboard of these results.",
    )


class JobSearchRequest(BaseModel):
    """Request body for ``POST /jobs:search``."""

    composition: Composition | None = Field(
        default=None,
        description=(
            "Oxide glass composition as a mapping of oxide formula to mol%. "
            "Values are rescaled to sum to 100%. "
            "Example: {'SiO2': 70, 'Na2O': 15, 'CaO': 15}"
        ),
    )
    potential: Potential | None = None
    analyses: list[str] | None = None
    tags: list[str] | None = Field(
        default=None,
        description="Filter to jobs with all specified tags",
    )
    statuses: list[JobStatus] | None = Field(
        default=None,
        description=("Filter to jobs with these statuses. If not provided, all statuses are included."),
    )
    created_after: datetime | None = Field(
        default=None,
        description=(
            "Only return jobs created at or after this time (inclusive). "
            "Accepts an ISO 8601 datetime, e.g. '2026-01-01T00:00:00Z'."
        ),
    )
    created_before: datetime | None = Field(
        default=None,
        description=(
            "Only return jobs created at or before this time (inclusive). "
            "Accepts an ISO 8601 datetime, e.g. '2026-06-30T23:59:59Z'."
        ),
    )


class JobSearchMatch(BaseModel):
    """A single match from a job search."""

    job_id: str
    composition: Composition
    potential: Potential
    tags: list[str] = Field(default_factory=list)
    analyses: list[str]
    status: JobStatus = JobStatus.COMPLETED
    created_at: str | None = None
    completed_at: str | None = None
    visualization_url: str = Field(
        default="",
        description="URL for an interactive HTML visualization dashboard of this job's results.",
    )


class JobSearchResponse(BaseModel):
    """Response for ``POST /jobs:search``."""

    matches: list[JobSearchMatch]


class TagsUpdate(BaseModel):
    """Request body for ``PUT /jobs/{id}/tags``."""

    tags: list[str] = Field(
        ...,
        description="New set of tags for the job (replaces existing tags).",
    )


class TagsResponse(BaseModel):
    """Response for tag operations on a job."""

    job_id: str
    tags: list[str]


# ---------------------------------------------------------------------------
# Glasses (materials) layer
# ---------------------------------------------------------------------------


class GlassJobSummary(BaseModel):
    """Per-job summary inside a glass composition listing."""

    job_id: str
    potential: Potential
    tags: list[str] = Field(default_factory=list)
    analyses: list[str] = Field(default_factory=list, description="Completed analysis types")
    completed_at: str | None = None
    urls: dict[str, str] = Field(default_factory=dict)


class GlassSummary(BaseModel):
    """Summary entry for one glass composition."""

    composition: Composition
    n_jobs: int
    jobs: list[GlassJobSummary] = Field(default_factory=list, description="Summary of each completed job")


class GlassListResponse(BaseModel):
    """Response for ``GET /glasses``."""

    glasses: list[GlassSummary]


class GlassPropertySource(BaseModel):
    """Provenance info linking a property back to its source job."""

    source_job: str
    potential: Potential
    computed_at: str | None = None


class AvailableStructure(BaseModel):
    """A quenched structure available for download."""

    job_id: str
    potential: Potential
    n_atoms: int
    visualization_url: str = Field(
        default="",
        description="URL for an interactive HTML visualization dashboard of this job's results.",
    )


class GlassLookupRequest(BaseModel):
    """Request body for ``POST /glasses:lookup``."""

    composition: Composition = Field(
        ...,
        description=(
            "Oxide glass composition as a mapping of oxide formula to mol%. "
            "Example: {'SiO2': 70, 'Na2O': 15, 'CaO': 15}"
        ),
    )


class GlassPropertiesResponse(BaseModel):
    """Aggregated properties for ``POST /glasses:lookup``."""

    composition: Composition
    properties: dict[str, dict] = Field(default_factory=dict)
    available_structures: list[AvailableStructure] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)


class GlassSearchRequest(BaseModel):
    """Request body for ``POST /glasses:search``."""

    composition: Composition = Field(
        ...,
        description=(
            "Oxide glass composition as a mapping of oxide formula to mol%. "
            "Values are rescaled to sum to 100%. "
            "Example: {'SiO2': 70, 'Na2O': 15, 'CaO': 15}"
        ),
    )
    potential: Potential | None = None
    tags: list[str] | None = Field(
        default=None,
        description="Filter to glasses with all specified tags",
    )
    threshold: float = Field(
        default=0.05,
        description=(
            "Maximum Euclidean distance in elemental atom-fraction space. "
            "Only glasses within this distance are returned. Use 0 for exact matches only."
        ),
    )
    max_results: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Maximum number of close matches to return",
    )


class GlassSearchMatch(BaseModel):
    """A single match from a glass composition search."""

    job_id: str
    composition: Composition
    potential: Potential
    tags: list[str] = Field(default_factory=list)
    analyses: list[str]
    similarity: float = Field(description="Similarity score: 1/(1+distance). 1.0 for exact matches.")
    match_type: str = Field(description="'exact' for identical composition, 'close' for nearby.")
    distance: float = Field(
        description="Euclidean distance in elemental atom-fraction space (0 for exact matches).",
    )
    completed_at: str | None = None
    visualization_url: str = Field(
        default="",
        description="URL for an interactive HTML visualization dashboard of this job's results.",
    )


class GlassSearchResponse(BaseModel):
    """Response for ``POST /glasses:search``."""

    matches: list[GlassSearchMatch]

# Architecture

For more information on the internal workings, this section provides an overview of how `amorphouspy` is organized internally.

## Workflow Overview

The following diagram shows the full simulation pipeline, from user input through workflows to output properties:

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 30, "rankSpacing": 60}} }%%
flowchart LR

   subgraph "User Input"
      UserStructure[User Structure]
      Database["Internal/External<br/>Database"]
      InputStructure["Initial<br/>Structure"]
      AdhocGeneration["Structure Generation"]
      Composition["Composition"]
      Density["Density"]
   end


    TemperatureProgram["Temperature<br/>Program"]
    Strain[Strain/Stress]
    GenericSimulationSettings["Generic Simulation<br/>Settings"]
    Others[...]
    FF[Interatomic Potential]

   subgraph "Workflows"
      WorkflowSettings["Workflow<br/>Settings"]
      MeltQuench["Melt-Quench<br/>Simulation"]
      StructureAnalysis["Structure<br/>Analysis"]
      ElasticModuliSimulation["Elastic Moduli<br/>Simulation"]
      ViscositySimulation["Viscosity<br/>Simulation"]
      CTESimulation["CTE<br/>Simulation"]
      AnisotropyAnalysis["Anisotropy<br/>Analysis"]
      DiffusionSimulation["Diffusion<br/>Simulation"]
      VDOSSimulation["VDOS<br/>Simulation"]
      OthersWorkflow[...]
   end

   subgraph "Output"
      GlassStructure["Glass<br/>Structure"]
      RDF[RDF]
      BondAngleDistribution["Bond Angle<br/>Distribution"]
      QnDistribution["Qn Values"]
      NetworkAnalysis["Network<br/>Analysis"]
      ElasticModuli["Elastic<br/>Moduli"]
      Viscosity[Viscosity]
      CTE[CTE]
      Anisotropy[Anisotropy]
      Diffusion["Self-Diffusion"]
      VDOS["VDOS"]
      Infrared["Infrared<br/>Response"]
      OthersOutput[...]
   end

   subgraph "Legend"
      Future[Future]
      Underway[Underway]
      Implemented[Implemented]
      Validated[Validated]
   end


   
   UserStructure --> InputStructure
   Database --> InputStructure
   AdhocGeneration --> InputStructure
   Density --> AdhocGeneration
   Composition --> AdhocGeneration
   
   InputStructure --> WorkflowSettings
   FF --> WorkflowSettings
   GenericSimulationSettings --> WorkflowSettings
   TemperatureProgram --> WorkflowSettings
   Strain --> WorkflowSettings
   Others --> WorkflowSettings
   

   GlassStructure --> InputStructure
   WorkflowSettings --> MeltQuench --> GlassStructure 
   WorkflowSettings --> StructureAnalysis
   WorkflowSettings --> ElasticModuliSimulation --> ElasticModuli
   WorkflowSettings --> ViscositySimulation --> Viscosity
   WorkflowSettings --> CTESimulation --> CTE
   WorkflowSettings --> AnisotropyAnalysis --> Anisotropy
   WorkflowSettings --> DiffusionSimulation --> Diffusion
   WorkflowSettings --> VDOSSimulation --> VDOS
   VDOSSimulation --> Infrared
   WorkflowSettings --> OthersWorkflow --> OthersOutput
   StructureAnalysis --> RDF
   StructureAnalysis --> BondAngleDistribution
   StructureAnalysis --> NetworkAnalysis
   StructureAnalysis --> QnDistribution 


%% Styling
   classDef future fill:#ea580c,stroke:#f97316,stroke-width:2px,color:#fff,font-weight:bold,font-size:22px;
   classDef implemented fill:#bbf7d0,stroke:#10b981,stroke-width:2px,color:#166534,font-weight:bold,font-size:22px;
   classDef validated fill:#059669,stroke:#10b981,stroke-width:2px,color:#fff,font-weight:bold,font-size:22px;
   classDef underway fill:#7c3aed,stroke:#8b5cf6,stroke-width:2px,color:#fff,font-weight:bold,font-size:22px;
   classDef none fill:#333333,stroke:#ffffff,stroke-width:2px,color:#fff,font-weight:bold,font-size:22px;


class Implemented,Density,Composition,AdhocGeneration,InputStructure,TemperatureProgram,WorkflowSettings,StructureAnalysis,NetworkAnalysis,BondAngleDistribution,RDF,QnDistribution,MeltQuench,GlassStructure,UserStructure,SystemSize,GenericSimulationSettings,DiffusionSimulation,Diffusion,VDOSSimulation,VDOS,Infrared implemented
class Validated validated
class Underway,ViscositySimulation,ElasticModuliSimulation,Strain,FF underway
class Future,CTESimulation,AnisotropyAnalysis,Database, future
class ElasticModuli,Viscosity,CTE,Anisotropy,Others,OthersWorkflow,OthersOutput none
```

## Package Organization

```
amorphouspy/
├── atoms/
│   ├── io.py                 # XYZ writer, distribution and angle-distribution file writers
│   ├── mass.py               # Atomic mass utilities (wraps ASE data)
│   ├── neighbors.py          # Cell-list neighbor search with periodic boundary conditions
│   └── shared.py             # Element type mapping, distribution counting, running mean, log downsampling
├── fabrication/
│   ├── composition.py        # Formula parsing, normalization, charge-neutrality checks
│   ├── density.py            # Fluegel empirical density model
│   ├── planner.py            # Formula-unit allocation, box sizing, system planning
│   ├── geometry.py           # Random atom placement, ASE structure builder
│   ├── pre_equilibration.py  # High-temperature pre-equilibration before melt-quench
│   ├── meltquench.py         # Core melt-quench simulation logic
│   └── meltquench_protocols.py  # Potential-specific multi-stage protocols
├── lammps/
│   ├── io.py                 # Reading LAMMPS output and dump files
│   ├── md.py                 # Single-point NVT/NPT molecular dynamics
│   ├── runner.py             # LAMMPS execution, error capture, MD/minimize/dynamical-matrix runners
│   └── potentials/
│       ├── potential.py           # Unified potential generator interface and selection
│       ├── _config.py             # Electrostatics configuration
│       ├── pmmcs_potential.py     # Pedone (PMMCS) Morse + Coulomb
│       ├── bjp_potential.py       # Bouhadja Born-Mayer-Huggins + Coulomb
│       ├── shik_potential.py      # SHIK Buckingham + r⁻²⁴ + Coulomb
│       ├── bmp_potential.py       # Bertani-Menziani-Pedone Morse + Buckingham + three-body + Coulomb
│       ├── du_teter_potential.py  # Du/Teter tabulated pair + Coulomb
│       ├── yang_potential.py      # Yang2026 Buckingham + Coulomb
│       ├── grace_potential.py     # GRACE-FS machine-learned potential (pair_style grace/fs)
│       └── mace_potential.py      # MACE via symmetrix (pair_style symmetrix/mace/foundation, GPU)
├── pipelines/
│   ├── meltquench.py         # Structure generation + melt-quench pipeline
│   └── viscosity.py          # Multi-temperature viscosity pipeline
└── properties/
    ├── elastic.py            # Elastic moduli via stress-strain finite differences
    ├── viscosity.py          # Viscosity via Green-Kubo (SACF integration)
    ├── cte.py                # CTE simulation with convergence checking
    ├── _cte_helpers.py       # Helpers for the CTE simulation workflows
    ├── cte_analysis.py       # CTE from NPT fluctuations and temperature scans
    ├── diffusion.py          # Mean-squared displacement and self-diffusion coefficients
    ├── structural/
    │   ├── all.py                # Comprehensive analysis pipeline + Plotly plotting
    │   ├── averaging.py          # Frame-averaging utility
    │   ├── rdf.py                # RDF g(r) and coordination n(r)
    │   ├── projected_rdf.py      # Spherical-harmonic projected RDFs for deformed glasses
    │   ├── qn.py                 # Qⁿ distribution and network connectivity
    │   ├── bond_angles.py        # O-X-O and X-O-X bond angle histograms
    │   ├── rings.py              # Guttman ring statistics
    │   ├── cavities.py           # Void/cavity volume analysis (pyMolDyn-style domains)
    │   └── structure_factor.py   # Structure factor S(q)
    └── vibrational/
        ├── simulation.py           # VACF route: NVE production blocks, block-averaged VDOS and VACF
        ├── harmonic_simulation.py  # Harmonic route: minimisation, dynamical matrix, VDOS, thermodynamics
        ├── vacf.py                 # Velocity autocorrelation function, total and per group
        ├── vdos.py                 # VDOS from velocity trajectories, total and per group
        ├── _trajectory.py          # Velocity-trajectory validation, chunking and power accumulation
        ├── dynamical_matrix.py     # Reading and diagonalising the LAMMPS dynamical matrix
        ├── harmonic.py             # Harmonic VDOS, partials and participation ratio
        ├── thermodynamics.py       # Harmonic vibrational thermodynamics from a VDOS
        ├── infrared.py             # IR oscillator strengths, dielectric function, optical constants
        ├── debye.py                # Debye level and reduced VDOS g(ν)/ν²
        ├── classification.py       # Element, oxygen and Qⁿ groups for partial spectra
        ├── units.py                # THz, cm⁻¹, meV and rad/ps conversions
        └── _common.py              # Shared constants and group helpers
```

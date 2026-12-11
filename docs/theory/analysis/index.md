# Structural Analysis

Tools for computing structural descriptors of amorphous materials. All analysis functions accept ASE `Atoms` objects and handle periodic boundary conditions automatically.

---

## Comprehensive Analysis

### `analyze_structure(atoms, ...)`

Runs the standard analyses in one call: density, RDFs, coordination, $Q^n$, bond angles, ring statistics and the structure factor. Cavities and tetrahedral distortion are not included; run `compute_cavities` and `compute_tetrahedral_distortion` separately.

It always returns a tuple `(mean_data, sem_data)` of two `StructureData` objects. For a single structure `mean_data` holds the results and every entry of `sem_data` is 0. With `frame_averaging=True` and a list of frames, `mean_data` holds the averages over the frames and `sem_data` their standard errors. Without `frame_averaging`, only the first frame of a list is analysed.

```python
from amorphouspy import analyze_structure
from amorphouspy.properties.structural.all import plot_analysis_results_plotly

data, _ = analyze_structure(glass_structure)

# Access individual results
print(f"Density: {data.density:.3f} g/cm³")
print(f"Network connectivity: {data.network.connectivity:.2f}")

# Generate interactive visualization
fig = plot_analysis_results_plotly(data)
fig.show()
```

The `StructureData` object groups results into logical categories:

| Attribute | Contents |
|---|---|
| `data.density` | Calculated density in g/cm³ |
| `data.rdfs` | Partial RDFs, distances, cumulative coordination numbers |
| `data.coordination` | Coordination distributions for oxygen, formers, and modifiers |
| `data.network` | $Q^n$ distribution, partial $Q^n$ by former species, network connectivity |
| `data.distributions` | Bond angle histograms (`bond_angles`), ring statistics (`rings`) |
| `data.structure_factor` | Neutron and X-ray $S(q)$, partial $S_{\alpha\beta}(q)$ |
| `data.elements` | Classified formers, modifiers, cutoffs, oxygen class counts/IDs |

---

## Element Classification

`analyze_structure` automatically classifies every element in the structure into one of three roles using the sets defined in `structural_analysis.py`:

| Role | Elements | Analysis treatment |
|---|---|---|
| **Formers** | Si, B, P, Ge, As, Sb, Te, V | Network-forming cations: coordination, $Q^n$, bond angles, rings, Former-O RDF panel |
| **Intermediates** | Al, Ti, Zr, Be, Zn, Pb, Bi, Nb, Ta, W, Mo, Ga, In, Sn, Fe, Cr | Treated as formers in all analysis |
| **Modifiers** | Li, Na, K, Rb, Cs, Mg, Ca, Sr, Ba, La, Y, Cd, Tl | Coordination only, Modifier-O RDF panel |

Oxygen is handled separately. Any element not in the above sets triggers a `warnings.warn` and falls back to the modifier role.

The resolved classification is available on the result:

```python
data, _ = analyze_structure(glass_structure)
print(data.elements.formers)    # e.g. ["Si", "Al"]
print(data.elements.modifiers)  # e.g. ["Na", "Ca"]
print(data.elements.cutoffs)    # e.g. {"Si": 2.0, "Al": 2.1, "Na": 3.4, "O": 1.9}
```

---

### `plot_analysis_results_plotly(data)`

Generates a multi-panel interactive Plotly figure with:

- All partial RDFs $g_{\alpha\beta}(r)$ overlaid with cumulative coordination numbers
- Coordination distributions for oxygen, formers, and modifiers
- $Q^n$ distribution bar chart
- Bond angle histograms for O-X-O and X-O-X
- Ring size distribution histogram
- Neutron and X-ray $S(q)$ with partial $S_{\alpha\beta}(q)$

---

## Individual Analysis Tools

Each analysis method has its own dedicated page with full parameter documentation, theory background, and code examples:

| Method | Page | Description |
|---|---|---|
| **Radial Distribution Function** | [RDF & Coordination](rdf.md) | $g(r)$, partial RDFs, running coordination numbers |
| **Projected RDF** | [Projected RDF](projected_rdf.md) | Uniaxial (Y₂₀) and shear (Y₂₁/Y₂₂) anisotropy from deformed glasses |
| **$Q^n$ Distribution** | [$Q^n$ & Network Connectivity](qn.md) | Bridging oxygen analysis, network connectivity |
| **Bond Angles** | [Bond Angle Distribution](bond_angles.md) | O-X-O and X-O-X angle histograms |
| **Tetrahedral Distortion** | [Tetrahedral Distortion](tetrahedra.md) | Order parameter $q$ and continuous shape measure $S(\mathrm{T\text{-}4})$ per tetrahedral former |
| **Ring Statistics** | [Ring Analysis](rings.md) | Guttman shortest-path ring counting on the bipartite T-O network |
| **Cavity Analysis** | [Cavity / Void Analysis](cavities.md) | Void volume and size distributions via mcubes voxelization |
| **Thermal Expansion** | [CTE Analysis](cte_analysis.md) | From NPT enthalpy-volume fluctuations |
| **Fictive Temperature** | [Fictive Temperature](fictive_temperature.md) | Glass/liquid line intersection of the melt-quench cooling curve |

---

## Neighbor Search

All analysis methods depend on neighbor finding. `amorphouspy` provides a cell-list based neighbor search that handles periodic boundary conditions efficiently.

### `get_neighbors(structure, cutoff)`

Uses a cell-list algorithm (with Numba JIT compilation for performance) to find all pairs of atoms within a given cutoff distance. The algorithm:

1. Divides the simulation box into cells of size ≥ cutoff
2. For each atom, only checks atoms in the same cell and up to 26 neighboring cells
3. Applies the minimum image convention along each **periodic** lattice vector, honouring
   `structure.pbc`, so slabs, wires and isolated molecules are handled correctly
4. Returns one entry per atom: the atom's own ID and the list of its neighbours' IDs

```python
from amorphouspy import get_neighbors

neighbors = get_neighbors(glass_structure, cutoff=3.0)
# [(central_id, [neighbour_ids]), ...] — one entry per atom, using the real
# atom IDs from the structure file, not array indices
for central_id, neighbour_ids in neighbors:
    print(central_id, neighbour_ids)
```

Instead of one cutoff for every pair, a dict keyed by atomic number applies a different
cutoff to each species pair. A non-positive value marks a pair as never bonded:

```python
# Si-O bonds only; O-O and Si-Si are excluded
neighbors = get_neighbors(glass_structure, cutoff={(14, 8): 1.8, (8, 8): 0.0, (14, 14): 0.0})
```

Pass `return_vectors=True` to also get the minimum-image bond vectors, as a `(k, 3)` array
per atom. These point from the neighbour to the central atom (`r_i - r_j`), the opposite
sign convention to ASE's `neighbor_list("D", ...)`. `target_types` and `neighbor_types`
restrict which species are searched and which count as neighbours.

This scales as $O(N)$ rather than the naïve $O(N^2)$, making it efficient for systems with thousands of atoms.

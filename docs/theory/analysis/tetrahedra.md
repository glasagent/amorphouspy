# Tetrahedral Distortion

The bond angle distribution shows how distorted tetrahedra are on average. The tetrahedral distortion analysis assigns two numbers to **every** tetrahedral network-former site (e.g. SiO₄, BO₄, AlO₄, PO₄) so that distortion can be mapped atom by atom, compared between former species, or correlated with other per-atom properties such as $Q^n$.

---

## Theory

### Tetrahedral sites

A former atom is a tetrahedral site when exactly four oxygen atoms lie within the bond cutoff. Formers with any other number of oxygen neighbours (for example BO₃, AlO₅ or under-coordinated defects) are not analysed but are counted per coordination number and returned, so the fraction of formers covered by the analysis is always known.

The centre-to-oxygen vectors $\mathbf{r}_k$ ($k = 1 \dots 4$) follow the minimum-image convention, so tetrahedra that cross the cell boundary are handled in orthogonal and triclinic cells.

### Tetrahedral order parameter $q$

The order parameter of Chau and Hardwick, in the normalisation of Errington and Debenedetti, uses only the six O–T–O angles $\psi_{jk}$:

$$
q = 1 - \frac{3}{8} \sum_{j=1}^{3} \sum_{k=j+1}^{4} \left( \cos\psi_{jk} + \frac{1}{3} \right)^2
$$

For a regular tetrahedron every angle is $\arccos(-1/3) \approx 109.47°$ and $q = 1$. The prefactor $3/8$ makes the average of $q$ over randomly oriented bonds zero. $q$ is never larger than 1 but can be negative for strongly collapsed units; it is not clipped. $q$ ignores bond lengths: a tetrahedron with four different but correctly oriented bonds still has $q = 1$.

### Continuous shape measure $S(\mathrm{T\text{-}4})$

The continuous shape measure of Zabrodsky, Peleg and Avnir measures the distance of the actual polyhedron to the closest regular tetrahedron of any size and orientation. In the convention of the SHAPE program:

$$
S = 100 \cdot \min_{R,\, s,\, \pi} \frac{\sum_k \left| \mathbf{Q}_k - s R\, \mathbf{P}_{\pi(k)} \right|^2}{\sum_k \left| \mathbf{Q}_k - \mathbf{Q}_0 \right|^2}
$$

where $\mathbf{Q}_k$ are the actual points centred on their centroid $\mathbf{Q}_0$, $\mathbf{P}$ is the regular reference tetrahedron with vertices $(\pm1, \pm1, \pm1)$ (even number of minus signs) centred on its centroid, $R$ is a proper rotation, $s$ a uniform scale factor and $\pi$ one of the $4! = 24$ assignments of the oxygens to the reference vertices.

$S = 0$ for a regular tetrahedron and $S \le 100$. Unlike $q$, $S$ responds to unequal bond lengths.

**Centre atom.** With `include_center=True` (default) the former atom is a fifth point that is always assigned to the centre of the reference tetrahedron, as in the ML4 polyhedra of SHAPE. A former that sits off the centre of its oxygen tetrahedron then raises $S$. With `include_center=False` only the four oxygens are compared.

**Closed form.** For each assignment $\pi$, rotation and scale are optimised analytically. With the cross-covariance matrix $H = P^\mathsf{T} Q$ and its singular values $\sigma_1 \ge \sigma_2 \ge \sigma_3$,

$$
c = \sigma_1 + \sigma_2 + d\,\sigma_3, \qquad d = \operatorname{sign}\det\left(V U^\mathsf{T}\right), \qquad
S_\pi = 100 \left( 1 - \frac{c^2}{|Q|^2\, |P|^2} \right)
$$

where $H = U \Sigma V^\mathsf{T}$ and $d$ restricts $R$ to proper rotations. $S$ is the minimum of $S_\pi$ over the 24 assignments. Because the regular tetrahedron has mirror planes, every improper alignment equals a proper alignment with a different vertex assignment, so for this reference shape the minimum does not depend on $d$. No numerical optimiser is needed, and all sites are processed in one vectorised step.

### Reference values

| Geometry | $q$ | $S(\mathrm{T\text{-}4})$ |
|---|---|---|
| Regular tetrahedron | 1 | 0 |
| Square planar | 0.5 | 33.33 |

Both values are exact for the ideal geometries and do not depend on `include_center`, because the former sits at the centroid of the oxygens in both cases.

---

## Usage

### `compute_tetrahedral_distortion(structure, cutoff, former_types, o_type, ...)`

```python
from amorphouspy import compute_tetrahedral_distortion

result = compute_tetrahedral_distortion(
    structure=glass_structure,
    cutoff=2.0,               # Si-O bond cutoff (Å)
    former_types=[14],        # Atomic numbers of network formers (Si)
    o_type=8,                 # Atomic number of oxygen
    include_center=True,      # Use the Si atom as fifth point of S
    order_parameter_bins=100,
    shape_measure_bins=100,
    shape_measure_range=(0.0, 20.0),
)

q_per_atom = result["order_parameter"]      # {atom_id: q}
s_per_atom = result["shape_measure"]        # {atom_id: S}
bin_centers, density = result["shape_measure_histogram"][14]
print(result["n_tetrahedra"], result["excluded_coordination"])
```

**Parameters:**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `structure` | `Atoms` or `list[Atoms]` | — | ASE Atoms object; a list uses only the first frame |
| `cutoff` | `float` or `dict[tuple[int, int], float]` | — | Former-O bond cutoff (Å), scalar or per pair `{(Z_i, Z_j): r}` |
| `former_types` | `list[int]` | — | Atomic numbers of network formers (e.g. `[14, 13]` for Si, Al) |
| `o_type` | `int` | `8` | Atomic number of oxygen |
| `include_center` | `bool` | `True` | Use the former atom as fifth point of $S$ (keyword only) |
| `order_parameter_bins` | `int` | `100` | Number of bins of the $q$ histogram on $(-0.5, 1.0)$ (keyword only) |
| `shape_measure_bins` | `int` | `100` | Number of bins of the $S$ histogram (keyword only) |
| `shape_measure_range` | `tuple[float, float]` | `(0.0, 20.0)` | Range of the $S$ histogram (keyword only) |

**Returns:** A dictionary with the keys:

| Key | Type | Description |
|---|---|---|
| `order_parameter` | `dict[int, float]` | $q$ per tetrahedral atom ID |
| `shape_measure` | `dict[int, float]` | $S$ per tetrahedral atom ID |
| `former_type` | `dict[int, int]` | Atomic number per tetrahedral atom ID |
| `order_parameter_histogram` | `dict[int, tuple[np.ndarray, np.ndarray]]` | Former Z → `(bin_centers, density)` of $q$ |
| `shape_measure_histogram` | `dict[int, tuple[np.ndarray, np.ndarray]]` | Former Z → `(bin_centers, density)` of $S$ |
| `n_tetrahedra` | `dict[int, int]` | Number of tetrahedral sites per former Z |
| `excluded_coordination` | `dict[int, dict[int, int]]` | Former Z → `{coordination_number: count}` of non-tetrahedral formers |
| `order_parameter_out_of_range` | `dict[int, int]` | Number of $q$ values outside $(-0.5, 1.0)$ per former Z |
| `shape_measure_out_of_range` | `dict[int, int]` | Number of $S$ values outside `shape_measure_range` per former Z |

Atom IDs are taken from the `"id"` array of the structure when present (e.g. LAMMPS dumps) and are 1-based indices otherwise, as in the other analysis functions. `n_tetrahedra`, `excluded_coordination` and the out-of-range counts hold every former in `former_types`; the histogram dicts only hold formers with at least one tetrahedral site.

### Example: Si and Al tetrahedra in an aluminosilicate glass

```python
import numpy as np
import plotly.graph_objects as go
from amorphouspy import compute_tetrahedral_distortion

result = compute_tetrahedral_distortion(
    glass_structure,
    cutoff={(14, 8): 2.0, (13, 8): 2.2},
    former_types=[14, 13],
)

fig = go.Figure()
for former, label in [(14, "SiO₄"), (13, "AlO₄")]:
    if former not in result["shape_measure_histogram"]:
        continue
    bin_centers, density = result["shape_measure_histogram"][former]
    fig.add_trace(go.Scatter(x=bin_centers, y=density, name=label))
fig.update_layout(xaxis_title="S(T-4)", yaxis_title="P(S)")
fig.show()

# Mean and spread per former, from the per-atom values
for former in (14, 13):
    values = [s for atom_id, s in result["shape_measure"].items() if result["former_type"][atom_id] == former]
    if values:
        print(former, np.mean(values), np.std(values))
```

---

## Notes

> **Cutoff:** choose the cutoff at the first minimum of the former-O RDF (typically ~2.0 Å for Si-O and ~2.2 Å for Al-O). Too short a cutoff turns tetrahedra into 3-coordinated sites, which then show up in `excluded_coordination`.

> **Excluded sites:** formers that are not 4-coordinated are never dropped silently. Check `excluded_coordination` against `n_tetrahedra` to see how much of each former species was analysed. For boron, the ratio gives the BO₃/BO₄ split at the chosen cutoff.

> **Histogram normalisation:** the density is divided by the number of tetrahedra of that former, so it integrates to the fraction of sites **inside** the histogram range, not to 1. Values outside the range are counted in `order_parameter_out_of_range` and `shape_measure_out_of_range`. If many $S$ values are out of range, widen `shape_measure_range`.

> **Frames:** a list of frames is not averaged; only the first frame is analysed. Call the function once per frame to follow distortion along a trajectory.

---

## References

Chau, P.-L. & Hardwick, A. J. A new order parameter for tetrahedral configurations. *Mol. Phys.* **93**, 511–518 (1998). <https://doi.org/10.1080/002689798169195>

Errington, J. R. & Debenedetti, P. G. Relationship between structural order and the anomalies of liquid water. *Nature* **409**, 318–321 (2001). <https://doi.org/10.1038/35053024>

Zabrodsky, H., Peleg, S. & Avnir, D. Continuous symmetry measures. *J. Am. Chem. Soc.* **114**, 7843–7851 (1992). <https://doi.org/10.1021/ja00046a033>

Pinsky, M. & Avnir, D. Continuous symmetry measures. 5. The classical polyhedra. *Inorg. Chem.* **37**, 5575–5582 (1998). <https://doi.org/10.1021/ic9804925>

Alvarez, S., Alemany, P., Casanova, D., Cirera, J., Llunell, M. & Avnir, D. Shape maps and polyhedral interconversion paths in transition metal chemistry. *Coord. Chem. Rev.* **249**, 1693–1708 (2005). <https://doi.org/10.1016/j.ccr.2005.03.031>

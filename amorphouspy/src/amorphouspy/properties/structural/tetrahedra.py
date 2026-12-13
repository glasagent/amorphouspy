"""Tetrahedral distortion analysis for network-former sites in oxide glasses.

Author: Achraf Atila (achraf.atila@bam.de)

This module quantifies how far each tetrahedral network-former unit
(e.g. SiO4, BO4, AlO4 or PO4) deviates from a regular tetrahedron. A former
counts as a tetrahedral site when exactly four oxygen atoms lie within the
bond cutoff; every other former is counted per coordination number and
reported, never dropped silently.

Currently implemented:

- compute_tetrahedral_distortion: Per-site tetrahedral order parameter q
  and continuous shape measure S(T-4), with per-former histograms and
  counts of excluded and out-of-range sites.

Two complementary, dimensionless metrics are computed:

- Tetrahedral order parameter q (Chau & Hardwick 1998, in the normalisation
  of Errington & Debenedetti 2001). It uses only the six O-T-O angles:
  q = 1 for a regular tetrahedron, q = 0.5 for a square-planar unit, and
  q can become negative for strongly distorted units.
- Continuous shape measure S(T-4) (Zabrodsky, Peleg & Avnir 1992; Pinsky &
  Avnir 1998), in the convention of the SHAPE program (Alvarez et al. 2005).
  It uses the full geometry, bond lengths included, and runs from 0 (regular
  tetrahedron) to 100. A square-planar unit gives 33.33.

References:
    Chau, P.-L. & Hardwick, A. J. A new order parameter for tetrahedral
    configurations. Mol. Phys. 93, 511-518 (1998).
    https://doi.org/10.1080/002689798169195

    Errington, J. R. & Debenedetti, P. G. Relationship between structural
    order and the anomalies of liquid water. Nature 409, 318-321 (2001).
    https://doi.org/10.1038/35053024

    Zabrodsky, H., Peleg, S. & Avnir, D. Continuous symmetry measures.
    J. Am. Chem. Soc. 114, 7843-7851 (1992).
    https://doi.org/10.1021/ja00046a033

    Pinsky, M. & Avnir, D. Continuous symmetry measures. 5. The classical
    polyhedra. Inorg. Chem. 37, 5575-5582 (1998).
    https://doi.org/10.1021/ic9804925

    Alvarez, S., Alemany, P., Casanova, D., Cirera, J., Llunell, M. & Avnir, D.
    Shape maps and polyhedral interconversion paths in transition metal
    chemistry. Coord. Chem. Rev. 249, 1693-1708 (2005).
    https://doi.org/10.1016/j.ccr.2005.03.031
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from amorphouspy.atoms.neighbors import get_neighbors

if TYPE_CHECKING:
    from ase import Atoms

    from amorphouspy.properties.structural.qn import CutoffSpec

# Number of oxygen neighbours that makes a former a tetrahedral site.
TETRAHEDRAL_COORDINATION = 4

# Histogram range of the order parameter q. q <= 1 always; values below
# -0.5 only occur for heavily collapsed units and are counted as out of range.
ORDER_PARAMETER_RANGE = (-0.5, 1.0)

# S is reported on the 0-100 scale of the SHAPE program.
SHAPE_MEASURE_SCALE = 100.0

# cos(109.47 deg) = -1/3, so (cos psi + 1/3) vanishes for a regular tetrahedron.
ORDER_PARAMETER_COSINE_OFFSET = 1.0 / 3.0

# Normalisation that maps the ideal-gas average of q to 0 (Errington & Debenedetti 2001).
ORDER_PARAMETER_PREFACTOR = 3.0 / 8.0

# Vertices of a regular tetrahedron centred on the origin: (+-1, +-1, +-1)
# with an even number of minus signs.
IDEAL_TETRAHEDRON_VERTICES = np.array(
    [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ]
)

# All 4! = 24 assignments of the four oxygens to the reference vertices, shape (24, 4).
VERTEX_PERMUTATIONS = np.array(list(itertools.permutations(range(TETRAHEDRAL_COORDINATION))))


def _tetrahedral_order_parameter(bond_vectors: np.ndarray) -> np.ndarray:
    """Compute the tetrahedral order parameter q for each site.

    q = 1 - 3/8 * sum_{j<k} (cos psi_jk + 1/3)^2, summed over the six
    O-T-O angles psi_jk of a site.

    Args:
        bond_vectors: Centre-to-oxygen vectors in Å, shape (n_sites, 4, 3).

    Returns:
        Order parameter q per site, shape (n_sites,). Dimensionless, not clipped.

    """
    unit_vectors = bond_vectors / np.linalg.norm(bond_vectors, axis=2, keepdims=True)
    cosine_matrix = np.einsum("nai,nbi->nab", unit_vectors, unit_vectors)
    pair_rows, pair_columns = np.triu_indices(TETRAHEDRAL_COORDINATION, k=1)
    pair_cosines = cosine_matrix[:, pair_rows, pair_columns]
    # q is 1 minus a sum of squares, so q <= 1 holds exactly in floating point.
    return 1.0 - ORDER_PARAMETER_PREFACTOR * np.sum((pair_cosines + ORDER_PARAMETER_COSINE_OFFSET) ** 2, axis=1)


def _continuous_shape_measure_t4(bond_vectors: np.ndarray, *, include_center: bool) -> np.ndarray:
    """Compute the continuous shape measure S(T-4) for each site in closed form.

    For each of the 24 assignments of the oxygens to the vertices of the
    reference tetrahedron, both point sets are centred on their centroids and
    the optimal rotation and scale follow from the singular values of the
    3x3 cross-covariance matrix H = P^T Q (Kabsch). With c = s1 + s2 + d*s3,
    where d = sign(det(V U^T)) keeps the rotation proper, the measure of that
    assignment is S = 100 * (1 - c^2 / (|Q|^2 |P|^2)). The result is the
    minimum over the 24 assignments.

    All sites are processed at once, with three float64 arrays of shape
    (n_sites, 24, 3, 3) plus SVD workspace: the peak memory of a full
    ``compute_tetrahedral_distortion`` call is roughly 10 kB per site
    (about 0.8 GB for 67,600 SiO4 sites).

    Args:
        bond_vectors: Centre-to-oxygen vectors in Å, shape (n_sites, 4, 3).
        include_center: If True, the central atom (the origin of the vectors)
            is a fifth point that maps to the centre of the reference
            tetrahedron, as in the ML4 convention of SHAPE. If False, only
            the four oxygens are compared.

    Returns:
        Shape measure S per site, shape (n_sites,), dimensionless in [0, 100].

    """
    n_sites = bond_vectors.shape[0]
    n_permutations = len(VERTEX_PERMUTATIONS)
    site_points = bond_vectors
    reference_points = IDEAL_TETRAHEDRON_VERTICES[VERTEX_PERMUTATIONS]  # (24, 4, 3)
    if include_center:
        # The central atom sits at the origin of the bond vectors and is
        # always assigned to the centre of the reference tetrahedron.
        site_points = np.concatenate([site_points, np.zeros((n_sites, 1, 3))], axis=1)
        reference_points = np.concatenate([reference_points, np.zeros((n_permutations, 1, 3))], axis=1)

    centered_site_points = site_points - site_points.mean(axis=1, keepdims=True)
    centered_reference_points = reference_points - reference_points.mean(axis=1, keepdims=True)
    site_norm_sq = np.einsum("nmi,nmi->n", centered_site_points, centered_site_points)
    reference_norm_sq = np.einsum("pmi,pmi->p", centered_reference_points, centered_reference_points)

    # H = P^T Q for every site and every vertex assignment: (n_sites, 24, 3, 3).
    cross_covariance = np.einsum("pmi,nmj->npij", centered_reference_points, centered_site_points)
    left_vectors, singular_values, right_vectors_t = np.linalg.svd(cross_covariance)
    # d = sign(det(V U^T)) = det(V) * det(U) for orthogonal U, V. Flipping the
    # smallest singular value when d = -1 restricts the fit to proper rotations.
    # The regular tetrahedron has mirror planes, so an improper alignment equals a
    # proper one with another vertex assignment: d changes individual assignments
    # but never the minimum over all 24.
    rotation_sign = np.sign(np.linalg.det(right_vectors_t) * np.linalg.det(left_vectors))
    max_overlap = singular_values[..., 0] + singular_values[..., 1] + rotation_sign * singular_values[..., 2]

    shape_measure_per_assignment = SHAPE_MEASURE_SCALE * (
        1.0 - max_overlap**2 / (site_norm_sq[:, np.newaxis] * reference_norm_sq[np.newaxis, :])
    )
    shape_measure = shape_measure_per_assignment.min(axis=1)
    # S >= 0 mathematically; the clip only removes round-off negatives (~1e-14)
    # for (near-)perfect tetrahedra.
    return np.maximum(shape_measure, 0.0)


def _normalized_histogram(
    values: np.ndarray,
    n_bins: int,
    value_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Histogram values, normalised by the total number of values.

    The density is counts / (n_values * bin_width), so it integrates to the
    fraction of values inside ``value_range``, not to 1. Both range edges
    count as inside, as in ``np.histogram``.

    Args:
        values: Non-empty 1D array of values to histogram.
        n_bins: Number of bins.
        value_range: Lower and upper edge of the histogram.

    Returns:
        A 3-tuple containing:
            bin_centers: Bin centres, shape (n_bins,).
            density: Normalised histogram, shape (n_bins,).
            n_out_of_range: Number of values outside ``value_range``.

    """
    counts, bin_edges = np.histogram(values, bins=n_bins, range=value_range)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    density = counts / (len(values) * np.diff(bin_edges))
    lower_edge, upper_edge = value_range
    n_out_of_range = int(np.count_nonzero((values < lower_edge) | (values > upper_edge)))
    return bin_centers, density, n_out_of_range


def compute_tetrahedral_distortion(
    structure: Atoms | list[Atoms],
    cutoff: CutoffSpec,
    former_types: list[int],
    o_type: int = 8,
    *,
    include_center: bool = True,
    order_parameter_bins: int = 100,
    shape_measure_bins: int = 100,
    shape_measure_range: tuple[float, float] = (0.0, 20.0),
) -> dict[str, Any]:
    """Compute the tetrahedral order parameter and continuous shape measure of every tetrahedral former.

    A former atom is a tetrahedral site when exactly four oxygen atoms lie
    within ``cutoff``. Every other former (under- or over-coordinated,
    including formers without any oxygen neighbour) is counted in
    ``'excluded_coordination'`` per former type and coordination number, and
    does not appear in the per-atom results.

    Centre-to-oxygen vectors come from :func:`get_neighbors` with
    ``return_vectors=True``. They follow the minimum-image convention, so
    tetrahedra that cross a periodic boundary are handled in orthogonal and
    triclinic cells, and the coordinates need not be wrapped.

    Tetrahedral order parameter q (Chau & Hardwick 1998; Errington &
    Debenedetti 2001)::

        q = 1 - 3/8 * sum_{j<k} (cos psi_jk + 1/3)^2

    summed over the six O-T-O angles psi_jk. A regular tetrahedron gives
    q = 1 and a square-planar unit q = 0.5. q is not clipped and can be
    negative for strongly distorted units. q ignores bond lengths.

    Continuous shape measure S(T-4) (Zabrodsky, Peleg & Avnir 1992; Pinsky &
    Avnir 1998), in the convention of the SHAPE program (Alvarez et al. 2005)::

        S = 100 * min sum_k |Q_k - P_k|^2 / sum_k |Q_k - Q0|^2

    where Q are the actual points centred on their centroid Q0, P is the
    regular reference tetrahedron, and the minimum runs over rotation, uniform
    scale and the 24 assignments of the oxygens to the reference vertices.
    The minimisation over rotation and scale is solved in closed form via the
    singular values of the 3x3 cross-covariance matrix, restricted to proper
    rotations. S = 0 for a regular tetrahedron of any size and orientation,
    and S = 33.33 for a square-planar unit; S never exceeds 100. Unlike q, S
    is sensitive to unequal bond lengths.

    Histograms are computed per former type. The density is normalised by the
    number of tetrahedra of that former, so it integrates to the fraction of
    sites inside the histogram range. Sites outside the range are counted in
    ``'order_parameter_out_of_range'`` and ``'shape_measure_out_of_range'``.

    Args:
        structure: The atomic structure as ASE object. Pass a list to use the
            first frame; there is no averaging over frames.
        cutoff: Former-O bond cutoff in Å, either a scalar or a per-pair dict
            ``{(Z_i, Z_j): r_cut}`` (e.g. ``{(14, 8): 2.0, (13, 8): 2.2}``).
            Choose it at the first minimum of the former-O RDF.
        former_types: Atomic numbers of the network formers to analyse
            (e.g. ``[14, 13]`` for Si and Al).
        o_type: Atomic number of oxygen. Defaults to 8.
        include_center: If True (default), the central atom is a fifth point
            of the shape measure that maps to the centre of the reference
            tetrahedron (ML4 convention of SHAPE), so an off-centre former
            raises S. If False, only the four oxygens are compared. q does
            not depend on this setting.
        order_parameter_bins: Number of bins of the q histogram on
            (-0.5, 1.0). Defaults to 100.
        shape_measure_bins: Number of bins of the S histogram. Defaults to 100.
        shape_measure_range: Range of the S histogram. Defaults to (0.0, 20.0).

    Returns:
        Dictionary with keys:
            - ``'order_parameter'``: ``dict[int, float]``, q per tetrahedral
              atom ID (the ``"id"`` array if present, else 1-based indices).
            - ``'shape_measure'``: ``dict[int, float]``, S per tetrahedral atom ID.
            - ``'former_type'``: ``dict[int, int]``, atomic number per
              tetrahedral atom ID.
            - ``'order_parameter_histogram'``: ``dict[int, tuple[np.ndarray, np.ndarray]]``,
              former atomic number to ``(bin_centers, density)`` of q.
            - ``'shape_measure_histogram'``: ``dict[int, tuple[np.ndarray, np.ndarray]]``,
              former atomic number to ``(bin_centers, density)`` of S.
            - ``'n_tetrahedra'``: ``dict[int, int]``, number of tetrahedral
              sites per former atomic number.
            - ``'excluded_coordination'``: ``dict[int, dict[int, int]]``,
              former atomic number to ``{coordination_number: count}`` of the
              formers that are not 4-coordinated.
            - ``'order_parameter_out_of_range'``: ``dict[int, int]``, number of
              q values outside (-0.5, 1.0) per former atomic number.
            - ``'shape_measure_out_of_range'``: ``dict[int, int]``, number of
              S values outside ``shape_measure_range`` per former atomic number.

        ``'n_tetrahedra'``, ``'excluded_coordination'`` and the out-of-range
        dicts hold every former in ``former_types``. The histogram dicts only
        hold formers with at least one tetrahedral site. Without any
        tetrahedral site the per-atom and histogram dicts are empty.

    Raises:
        ValueError: If ``former_types`` is empty or contains ``o_type``.

    Example:
        ```pycon
        >>> from ase.io import read
        >>> structure = read('glass.xyz')
        >>> result = compute_tetrahedral_distortion(structure, cutoff=2.0, former_types=[14])
        >>> bin_centers, density = result['shape_measure_histogram'][14]
        >>> mean_shape_measure = np.mean(list(result['shape_measure'].values()))

        ```
    """
    if not former_types:
        msg = "former_types must contain at least one atomic number."
        raise ValueError(msg)
    if o_type in former_types:
        msg = f"o_type ({o_type}) must not be one of the former_types {former_types}."
        raise ValueError(msg)
    if isinstance(structure, list):
        structure = cast("Atoms", structure[0])

    neighbor_rows = get_neighbors(
        structure,
        cutoff=cutoff,
        target_types=former_types,
        neighbor_types=[o_type],
        return_vectors=True,
    )
    atomic_numbers = structure.get_atomic_numbers()

    tetrahedron_ids: list[int] = []
    tetrahedron_types: list[int] = []
    tetrahedron_bond_vectors: list[np.ndarray] = []
    excluded_coordination: dict[int, dict[int, int]] = {former: {} for former in former_types}
    # get_neighbors returns one row per atom, in array order, so each row
    # lines up with its atomic number.
    for (central_id, oxygen_ids, neighbor_to_center_vectors), atomic_number in zip(
        neighbor_rows, atomic_numbers, strict=True
    ):
        former = int(atomic_number)
        if former not in excluded_coordination:
            continue
        coordination_number = len(oxygen_ids)
        if coordination_number == TETRAHEDRAL_COORDINATION:
            tetrahedron_ids.append(int(central_id))
            tetrahedron_types.append(former)
            # get_neighbors gives r_center - r_oxygen; negate to point from the centre to each oxygen.
            tetrahedron_bond_vectors.append(-neighbor_to_center_vectors)
        else:
            counts = excluded_coordination[former]
            counts[coordination_number] = counts.get(coordination_number, 0) + 1

    types_array = np.array(tetrahedron_types, dtype=np.int64)
    n_tetrahedra = {former: int(np.count_nonzero(types_array == former)) for former in former_types}
    result: dict[str, Any] = {
        "order_parameter": {},
        "shape_measure": {},
        "former_type": dict(zip(tetrahedron_ids, tetrahedron_types, strict=True)),
        "order_parameter_histogram": {},
        "shape_measure_histogram": {},
        "n_tetrahedra": n_tetrahedra,
        "excluded_coordination": {
            former: dict(sorted(counts.items())) for former, counts in excluded_coordination.items()
        },
        "order_parameter_out_of_range": dict.fromkeys(former_types, 0),
        "shape_measure_out_of_range": dict.fromkeys(former_types, 0),
    }
    if not tetrahedron_ids:
        return result

    bond_vectors = np.stack(tetrahedron_bond_vectors).astype(np.float64)
    order_parameter = _tetrahedral_order_parameter(bond_vectors)
    shape_measure = _continuous_shape_measure_t4(bond_vectors, include_center=include_center)
    result["order_parameter"] = dict(zip(tetrahedron_ids, order_parameter.tolist(), strict=True))
    result["shape_measure"] = dict(zip(tetrahedron_ids, shape_measure.tolist(), strict=True))

    for former in former_types:
        if n_tetrahedra[former] == 0:
            continue
        is_former = types_array == former
        q_centers, q_density, q_out_of_range = _normalized_histogram(
            order_parameter[is_former], order_parameter_bins, ORDER_PARAMETER_RANGE
        )
        s_centers, s_density, s_out_of_range = _normalized_histogram(
            shape_measure[is_former], shape_measure_bins, shape_measure_range
        )
        result["order_parameter_histogram"][former] = (q_centers, q_density)
        result["shape_measure_histogram"][former] = (s_centers, s_density)
        result["order_parameter_out_of_range"][former] = q_out_of_range
        result["shape_measure_out_of_range"][former] = s_out_of_range

    return result

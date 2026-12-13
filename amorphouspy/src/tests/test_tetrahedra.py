"""Tests for amorphouspy.properties.structural.tetrahedra."""

import itertools

import numpy as np
import pytest
from amorphouspy.properties.structural.tetrahedra import compute_tetrahedral_distortion
from ase import Atoms

BOX_LENGTH = 10.0  # Å
BOND_LENGTH = 1.6  # T-O distance in Å
CUTOFF = 2.0  # Å
DISTORTED_CUTOFF = 2.4  # Å, wide enough for O displaced by up to 0.25 Å per component
DISTORTION_AMPLITUDE = 0.25  # Å, maximum O displacement per Cartesian component
SQUARE_PLANAR_SHAPE_MEASURE = 100.0 / 3.0  # SHAPE value of SP-4 against T-4

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _regular_tetrahedron_offsets(bond_length: float = BOND_LENGTH) -> np.ndarray:
    """Return centre-to-oxygen vectors (4, 3) of a regular tetrahedron with the given bond length."""
    vertices = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
    return vertices / np.sqrt(3.0) * bond_length


def _square_planar_offsets(bond_length: float = BOND_LENGTH) -> np.ndarray:
    """Return centre-to-oxygen vectors (4, 3) of a square-planar unit in the xy-plane."""
    return np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]) * bond_length


def _trigonal_planar_offsets(bond_length: float = BOND_LENGTH) -> np.ndarray:
    """Return centre-to-oxygen vectors (3, 3) of a trigonal-planar unit in the xy-plane."""
    angles = np.deg2rad([0.0, 120.0, 240.0])
    return np.column_stack([np.cos(angles), np.sin(angles), np.zeros(3)]) * bond_length


def _trigonal_bipyramid_offsets(bond_length: float = BOND_LENGTH) -> np.ndarray:
    """Return centre-to-oxygen vectors (5, 3) of a trigonal bipyramid."""
    axial = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]) * bond_length
    return np.vstack([_trigonal_planar_offsets(bond_length), axial])


def _distorted_tetrahedron_offsets(rng: np.random.Generator) -> np.ndarray:
    """Return a regular tetrahedron with every O displaced uniformly by up to DISTORTION_AMPLITUDE per component."""
    return _regular_tetrahedron_offsets() + rng.uniform(-DISTORTION_AMPLITUDE, DISTORTION_AMPLITUDE, size=(4, 3))


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Return a uniformly random proper rotation matrix (3, 3)."""
    q_matrix, r_matrix = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation = q_matrix * np.sign(np.diag(r_matrix))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1.0
    return rotation


def _atoms_with_units(
    units: list[tuple[int, np.ndarray, np.ndarray]],
    cell: np.ndarray | None = None,
) -> Atoms:
    """Build a periodic structure from (former Z, centre position, O offsets) units; positions are wrapped."""
    numbers: list[int] = []
    positions: list[np.ndarray] = []
    for former, center, oxygen_offsets in units:
        numbers.append(former)
        positions.append(np.asarray(center, dtype=float))
        numbers.extend([8] * len(oxygen_offsets))
        positions.extend(np.asarray(center, dtype=float) + oxygen_offsets)
    if cell is None:
        cell = np.diag([BOX_LENGTH] * 3)
    atoms = Atoms(numbers=numbers, positions=np.array(positions), cell=cell, pbc=True)
    atoms.wrap()
    return atoms


def _single_unit(oxygen_offsets: np.ndarray, former: int = 14) -> Atoms:
    """Return a box with one former at the box centre and its oxygens."""
    return _atoms_with_units([(former, np.full(3, BOX_LENGTH / 2), oxygen_offsets)])


def _brute_force_order_parameter(bond_vectors: np.ndarray) -> float:
    """Reference q from an explicit loop over the six O-T-O angles."""
    total = 0.0
    for j, k in itertools.combinations(range(4), 2):
        cosine = np.dot(bond_vectors[j], bond_vectors[k]) / (
            np.linalg.norm(bond_vectors[j]) * np.linalg.norm(bond_vectors[k])
        )
        total += (cosine + 1.0 / 3.0) ** 2
    return 1.0 - 3.0 / 8.0 * total


def _brute_force_shape_measure(bond_vectors: np.ndarray, *, include_center: bool) -> float:
    """Reference S(T-4) with an explicit Kabsch rotation, optimal scale and residual for all 24 assignments."""
    vertices = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
    best_measure = np.inf
    for permutation in itertools.permutations(range(4)):
        points = bond_vectors
        reference = vertices[list(permutation)]
        if include_center:
            points = np.vstack([points, np.zeros(3)])
            reference = np.vstack([reference, np.zeros(3)])
        centered_points = points - points.mean(axis=0)
        centered_reference = reference - reference.mean(axis=0)
        # Kabsch: proper rotation R that best maps the reference onto the points.
        u_matrix, _, vt_matrix = np.linalg.svd(centered_reference.T @ centered_points)
        reflection_fix = np.sign(np.linalg.det(vt_matrix.T @ u_matrix.T))
        rotation = vt_matrix.T @ np.diag([1.0, 1.0, reflection_fix]) @ u_matrix.T
        rotated_reference = centered_reference @ rotation.T
        scale = np.sum(centered_points * rotated_reference) / np.sum(rotated_reference**2)
        residual = np.sum((centered_points - scale * rotated_reference) ** 2) / np.sum(centered_points**2)
        best_measure = min(best_measure, 100.0 * residual)
    return best_measure


# ---------------------------------------------------------------------------
# Reference geometries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("include_center", [True, False])
def test_compute_tetrahedral_distortion_regular_tetrahedron(include_center: bool) -> None:  # noqa: FBT001
    """Regular SiO4 → q = 1 and S = 0."""
    atoms = _single_unit(_regular_tetrahedron_offsets())
    result = compute_tetrahedral_distortion(atoms, cutoff=CUTOFF, former_types=[14], include_center=include_center)
    assert result["order_parameter"][1] == pytest.approx(1.0, abs=1e-10)
    assert result["shape_measure"][1] == pytest.approx(0.0, abs=1e-10)
    assert result["n_tetrahedra"] == {14: 1}


@pytest.mark.parametrize("include_center", [True, False])
def test_compute_tetrahedral_distortion_rotated_scaled_permuted(include_center: bool) -> None:  # noqa: FBT001
    """Randomly rotated, scaled and reordered regular tetrahedra still give q = 1 and S = 0."""
    rng = np.random.default_rng(20261212)
    for _ in range(5):
        bond_length = rng.uniform(1.4, 1.8)
        offsets = _regular_tetrahedron_offsets(bond_length) @ _random_rotation(rng).T
        offsets = offsets[rng.permutation(4)]
        atoms = _single_unit(offsets)
        result = compute_tetrahedral_distortion(atoms, cutoff=CUTOFF, former_types=[14], include_center=include_center)
        assert result["order_parameter"][1] == pytest.approx(1.0, abs=1e-10)
        assert result["shape_measure"][1] == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("include_center", [True, False])
def test_compute_tetrahedral_distortion_square_planar(include_center: bool) -> None:  # noqa: FBT001
    """Square-planar unit → q = 0.5 and S = 33.33 (SHAPE value of SP-4 against T-4)."""
    atoms = _single_unit(_square_planar_offsets())
    result = compute_tetrahedral_distortion(atoms, cutoff=CUTOFF, former_types=[14], include_center=include_center)
    assert result["order_parameter"][1] == pytest.approx(0.5, abs=1e-10)
    assert result["shape_measure"][1] == pytest.approx(SQUARE_PLANAR_SHAPE_MEASURE, abs=1e-3)


# ---------------------------------------------------------------------------
# Periodic boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shear", [0.0, 3.0])
def test_compute_tetrahedral_distortion_across_periodic_boundary(shear: float) -> None:
    """A tetrahedron split by the cell boundary gives the same q and S as the same tetrahedron unwrapped.

    shear = 0 is an orthogonal cell; shear = 3 Å tilts the b-vector along a (triclinic).
    """
    offsets = _distorted_tetrahedron_offsets(np.random.default_rng(7))
    cell = np.diag([BOX_LENGTH] * 3)
    cell[1, 0] = shear

    corner_center = np.array([0.3, 0.4, 0.2])
    atoms_split = _atoms_with_units([(14, corner_center, offsets)], cell=cell)
    positions = atoms_split.get_positions()
    raw_distances = np.linalg.norm(positions[1:] - positions[0], axis=1)
    assert np.any(raw_distances > DISTORTED_CUTOFF), "test geometry must actually cross the boundary"

    middle_center = np.array([BOX_LENGTH / 2 + shear / 2, BOX_LENGTH / 2, BOX_LENGTH / 2])
    atoms_whole = _atoms_with_units([(14, middle_center, offsets)], cell=cell)

    for include_center in (True, False):
        split = compute_tetrahedral_distortion(
            atoms_split, cutoff=DISTORTED_CUTOFF, former_types=[14], include_center=include_center
        )
        whole = compute_tetrahedral_distortion(
            atoms_whole, cutoff=DISTORTED_CUTOFF, former_types=[14], include_center=include_center
        )
        assert split["order_parameter"][1] == pytest.approx(whole["order_parameter"][1], abs=1e-10)
        assert split["shape_measure"][1] == pytest.approx(whole["shape_measure"][1], abs=1e-10)
        assert split["shape_measure"][1] == pytest.approx(
            _brute_force_shape_measure(offsets, include_center=include_center), abs=1e-8
        )


# ---------------------------------------------------------------------------
# Closed form against brute force
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("include_center", [True, False])
def test_compute_tetrahedral_distortion_matches_brute_force(include_center: bool) -> None:  # noqa: FBT001
    """Closed-form S and vectorised q agree with explicit references for 20 random distorted tetrahedra."""
    rng = np.random.default_rng(12345)
    for _ in range(20):
        offsets = _distorted_tetrahedron_offsets(rng)
        atoms = _single_unit(offsets)
        result = compute_tetrahedral_distortion(
            atoms, cutoff=DISTORTED_CUTOFF, former_types=[14], include_center=include_center
        )
        expected_shape_measure = _brute_force_shape_measure(offsets, include_center=include_center)
        assert expected_shape_measure > 0.01, "distortion must be non-trivial"
        assert result["shape_measure"][1] == pytest.approx(expected_shape_measure, abs=1e-8)
        assert result["order_parameter"][1] == pytest.approx(_brute_force_order_parameter(offsets), abs=1e-10)


# ---------------------------------------------------------------------------
# Site selection, IDs and former types
# ---------------------------------------------------------------------------


def test_compute_tetrahedral_distortion_excludes_and_counts_other_coordinations() -> None:
    """3- and 5-coordinated Si are counted in excluded_coordination and absent from per-atom results."""
    atoms = _atoms_with_units(
        [
            (14, np.array([2.5, 2.5, 2.5]), _regular_tetrahedron_offsets()),  # id 1
            (14, np.array([7.5, 7.5, 2.5]), _trigonal_planar_offsets()),  # id 6
            (14, np.array([2.5, 7.5, 7.5]), _trigonal_bipyramid_offsets()),  # id 10
        ]
    )
    result = compute_tetrahedral_distortion(atoms, cutoff=CUTOFF, former_types=[14])
    assert result["excluded_coordination"] == {14: {3: 1, 5: 1}}
    assert result["n_tetrahedra"] == {14: 1}
    for per_atom_key in ("order_parameter", "shape_measure", "former_type"):
        assert set(result[per_atom_key]) == {1}


def test_compute_tetrahedral_distortion_non_sequential_ids() -> None:
    """Keys of the per-atom dicts are the real IDs from the "id" array."""
    atoms = _single_unit(_regular_tetrahedron_offsets())
    atoms.set_array("id", np.array([101, 57, 9, 3, 77]))
    result = compute_tetrahedral_distortion(atoms, cutoff=CUTOFF, former_types=[14])
    assert set(result["order_parameter"]) == {101}
    assert set(result["shape_measure"]) == {101}
    assert result["former_type"] == {101: 14}


def test_compute_tetrahedral_distortion_two_former_types() -> None:
    """Si and Al get separate histograms and counts; per-pair cutoff dict is accepted."""
    atoms = _atoms_with_units(
        [
            (14, np.array([2.5, 2.5, 2.5]), _regular_tetrahedron_offsets()),  # id 1
            (13, np.array([7.5, 7.5, 7.5]), _square_planar_offsets()),  # id 6
        ]
    )
    result = compute_tetrahedral_distortion(atoms, cutoff={(14, 8): 2.0, (13, 8): 2.0}, former_types=[14, 13])
    assert result["n_tetrahedra"] == {14: 1, 13: 1}
    assert result["former_type"] == {1: 14, 6: 13}
    assert set(result["order_parameter_histogram"]) == {13, 14}
    assert set(result["shape_measure_histogram"]) == {13, 14}
    assert result["order_parameter"][1] == pytest.approx(1.0, abs=1e-10)
    assert result["order_parameter"][6] == pytest.approx(0.5, abs=1e-10)
    assert result["shape_measure"][6] == pytest.approx(SQUARE_PLANAR_SHAPE_MEASURE, abs=1e-3)
    # Default S range is (0, 20): the square-planar Al falls outside, the regular Si inside.
    assert result["shape_measure_out_of_range"] == {14: 0, 13: 1}
    assert result["order_parameter_out_of_range"] == {14: 0, 13: 0}

    q_centers, q_density = result["order_parameter_histogram"][14]
    q_width = q_centers[1] - q_centers[0]
    assert q_centers[np.argmax(q_density)] == pytest.approx(1.0, abs=q_width)
    q_centers_al, q_density_al = result["order_parameter_histogram"][13]
    assert q_centers_al[np.argmax(q_density_al)] == pytest.approx(0.5, abs=q_width)


def test_compute_tetrahedral_distortion_no_tetrahedra() -> None:
    """Only a SiO3 unit and an isolated Si → zero counts and empty results, no exception."""
    atoms = _atoms_with_units(
        [
            (14, np.array([2.5, 2.5, 2.5]), _trigonal_planar_offsets()),
            (14, np.array([7.5, 7.5, 7.5]), np.empty((0, 3))),
        ]
    )
    result = compute_tetrahedral_distortion(atoms, cutoff=CUTOFF, former_types=[14])
    assert result["n_tetrahedra"] == {14: 0}
    assert result["excluded_coordination"] == {14: {0: 1, 3: 1}}
    for empty_key in (
        "order_parameter",
        "shape_measure",
        "former_type",
        "order_parameter_histogram",
        "shape_measure_histogram",
    ):
        assert result[empty_key] == {}
    assert result["order_parameter_out_of_range"] == {14: 0}
    assert result["shape_measure_out_of_range"] == {14: 0}


# ---------------------------------------------------------------------------
# Histograms, inputs and validation
# ---------------------------------------------------------------------------


def test_compute_tetrahedral_distortion_out_of_range_counted() -> None:
    """S outside shape_measure_range is counted, and the histogram integrates to the in-range fraction (0)."""
    atoms = _single_unit(_square_planar_offsets())
    result = compute_tetrahedral_distortion(atoms, cutoff=CUTOFF, former_types=[14], shape_measure_range=(0.0, 10.0))
    assert result["shape_measure_out_of_range"] == {14: 1}
    _, s_density = result["shape_measure_histogram"][14]
    assert np.sum(s_density) == pytest.approx(0.0)


def test_compute_tetrahedral_distortion_histogram_bins_and_normalization() -> None:
    """Bin arguments set the histogram shapes; an in-range histogram integrates to 1."""
    atoms = _single_unit(_regular_tetrahedron_offsets())
    result = compute_tetrahedral_distortion(
        atoms, cutoff=CUTOFF, former_types=[14], order_parameter_bins=50, shape_measure_bins=40
    )
    q_centers, q_density = result["order_parameter_histogram"][14]
    s_centers, s_density = result["shape_measure_histogram"][14]
    assert q_centers.shape == q_density.shape == (50,)
    assert s_centers.shape == s_density.shape == (40,)
    assert q_centers[0] > -0.5
    assert q_centers[-1] < 1.0
    assert np.sum(q_density) * (q_centers[1] - q_centers[0]) == pytest.approx(1.0)
    assert np.sum(s_density) * (s_centers[1] - s_centers[0]) == pytest.approx(1.0)


def test_compute_tetrahedral_distortion_list_uses_first_frame() -> None:
    """Passing a list uses only the first frame."""
    regular = _single_unit(_regular_tetrahedron_offsets())
    square = _single_unit(_square_planar_offsets())
    result = compute_tetrahedral_distortion([regular, square], cutoff=CUTOFF, former_types=[14])
    assert result["order_parameter"][1] == pytest.approx(1.0, abs=1e-10)


def test_compute_tetrahedral_distortion_empty_former_types_raises() -> None:
    """An empty former_types list raises ValueError."""
    atoms = _single_unit(_regular_tetrahedron_offsets())
    with pytest.raises(ValueError, match="former_types must contain"):
        compute_tetrahedral_distortion(atoms, cutoff=CUTOFF, former_types=[])


def test_compute_tetrahedral_distortion_oxygen_as_former_raises() -> None:
    """o_type listed in former_types raises ValueError."""
    atoms = _single_unit(_regular_tetrahedron_offsets())
    with pytest.raises(ValueError, match="must not be one of the former_types"):
        compute_tetrahedral_distortion(atoms, cutoff=CUTOFF, former_types=[14, 8])

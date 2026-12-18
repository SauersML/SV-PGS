"""The prior's annotation design from a variant table's annotation columns."""

import numpy as np
import pytest
from scipy.interpolate import BSpline
from scipy.integrate import quad

from sv_pgs.annotation_design import (
    FREQUENCY, LawColumns, annotation_design, frequency_annotation, most_law_columns, smooth_shift_record, spline_basis, structural_records,
)
from sv_pgs.effect_law import FREQUENCY_SLOPE
from sv_pgs.memory_broker import HOST_PIECE_BYTES
from sv_pgs.prior_search import fit_hyperparameters, hyper_step
from sv_pgs.scale_mixture import (
    _sum_to_zero_rows, class_log_density, derived_lattice, embed_hyperparameters, initial_hyperparameters,
    scale_mixture_prior, without_annotations,
)
from sv_pgs.tilted_laws import Cavity
from tests.oracles import INDEPENDENT_EFFECTS, normal_means_point


def _table(rng: np.random.Generator, count: int):
    classes = rng.choice(3, size=count).astype(np.int64)
    annotations = {
        "quality": rng.uniform(0.2, 1.0, count),
        "in_gene": (rng.random(count) < 0.3).astype(np.float64),
        "log_length": np.where((classes > 0) & (rng.random(count) < 0.9), rng.normal(3.0, 1.0, count), np.nan),
        "distance": rng.exponential(1.0, count),
        "constant": np.ones(count),
        "kind": rng.choice(3, size=count).astype(np.int32),
    }
    legends = {"kind": ("a", "b", "c")}
    return classes, annotations, legends


def _prior(classes, design):
    nodes = np.linspace(np.log(1e-5), np.log(0.5), 24)
    return scale_mixture_prior(
        class_index=classes, log_variance_offset=np.zeros(classes.shape[0]), annotation_design=design.design,
        annotation_groups=design.groups, nodes=nodes, floor=nodes[0] - 1.0, top=nodes[-1],
    )


def test_each_annotation_becomes_one_named_group_of_a_full_rank_class_centred_design() -> None:
    rng = np.random.default_rng(11)
    classes, annotations, legends = _table(rng, 400)
    result = annotation_design(annotations, legends, class_index=classes, exclude=("quality",))
    assert result.design.shape == (400, len(result.names))
    # the reliability column and the constant one leave no column; the rest are there
    assert not any(name.startswith("quality") or name.startswith("constant") for name in result.names)
    assert sum(name.startswith("in_gene:contrast") for name in result.names) == 1
    assert "log_length:linear" in result.names and "log_length:missing" in result.names
    assert any(name.startswith("distance:spline") for name in result.names)
    assert sum(name.startswith("kind:contrast") for name in result.names) == 2
    # one named group per annotation, covering every column once, with a penalty per column
    covered = np.concatenate([group.columns for group in result.groups])
    assert np.array_equal(np.sort(covered), np.arange(result.design.shape[1]))
    assert [group.name for group in result.groups] == ["distance", "in_gene", "kind", "log_length"]
    for group in result.groups:
        assert group.penalty.shape == (group.columns.shape[0],) * 2
    # a smooth's linear term and missing state are free; its spline directions and a factor's contrasts are penalised
    for group in result.groups:
        for column, weight in zip(group.columns, np.diag(group.penalty)):
            name = result.names[column]
            assert (weight > 0.0) == ("spline" in name or "contrast" in name), name
    # the prior accepts it, and names each annotation's smoothing weight after it
    prior = _prior(classes, result)
    assert prior.scale_design.shape == result.design.shape
    assert any("(distance)" in block.name for block in prior.smoothing_blocks)
    start = initial_hyperparameters(prior)
    assert np.all(np.isfinite(class_log_density(prior, start.coefficients)))


def test_a_column_constant_within_every_class_and_a_dependent_column_are_dropped() -> None:
    rng = np.random.default_rng(3)
    classes = np.repeat(np.arange(2), 50)
    values = rng.normal(size=100)
    annotations = {"per_class": classes.astype(np.float64), "x": values, "twice_x": 2.0 * values + 1.0}
    result = annotation_design(annotations, {}, class_index=classes)
    assert not any(name.startswith("per_class") for name in result.names)
    # x and 2x + 1 share every column after standardizing (the same knots on the same standardized values): whichever
    # comes first in name order keeps its columns, and the other's are all dependent on them and dropped
    kept = {source: sum(name.split(":")[0] == source for name in result.names) for source in ("twice_x", "x")}
    assert kept["twice_x"] >= 2 and kept["x"] == 0


def test_an_annotation_with_the_wrong_length_is_refused() -> None:
    with pytest.raises(ValueError, match="one value per variant"):
        annotation_design({"x": np.zeros(3)}, {}, class_index=np.zeros(4, dtype=np.int64))


def test_a_group_with_no_penalized_column_has_one_learned_ridge() -> None:
    rng = np.random.default_rng(4)
    classes = rng.choice(2, size=200).astype(np.int64)
    # two distinct values that are not 0/1: a linear term, and no spline direction two values can support
    result = annotation_design({"binary_level": rng.choice([3.0, 7.0], size=200)}, {}, class_index=classes)
    (group,) = result.groups
    assert not np.any(group.penalty)
    prior = _prior(classes, result)
    (block,) = (block for block in prior.smoothing_blocks if block.name.startswith("annotation group"))
    assert block.name.endswith("(binary_level) null space")
    annotation_coordinates = prior.coefficient_size - result.design.shape[1] + np.arange(result.design.shape[1])
    np.testing.assert_array_equal(np.sort(block.coordinates), annotation_coordinates)
    assert np.linalg.matrix_rank(block.factor) == result.design.shape[1]
    # a proper prior with its own weight: none of the group's coefficients is left in the profiled null space
    np.testing.assert_allclose(prior.null_basis[annotation_coordinates], 0.0, atol=1e-10)


def test_a_nearly_dependent_column_is_dropped_by_the_priors_own_rank_test() -> None:
    # A signed length change that is zero for almost every record: its spline directions on the handful of positive
    # records are numerically dependent at the prior's tolerance, and the prior accepts what is kept.
    rng = np.random.default_rng(12)
    count = 200_000
    classes = (rng.random(count) < 0.1).astype(np.int64)
    change = np.where((classes == 1) & (rng.random(count) < 0.02), rng.integers(1, 3, count).astype(np.float64), 0.0)
    result = annotation_design({"len_change": change, "gene": (rng.random(count) < 0.3).astype(np.float64)}, {}, class_index=classes)
    _prior(classes, result)
    covered = np.concatenate([group.columns for group in result.groups])
    assert np.array_equal(np.sort(covered), np.arange(result.design.shape[1]))


# ------------------------------------------------------------------ missingness (review F19)


def test_an_annotation_constant_where_observed_keeps_its_missing_state() -> None:
    """The audit's first failure case: constant on its observed rows, missing elsewhere, within one class. The numeric
    basis has nothing to fit, but observed-versus-missing is a real distinction the prior must keep."""
    rng = np.random.default_rng(21)
    classes = np.zeros(300, dtype=np.int64)
    values = np.where(rng.random(300) < 0.6, 5.0, np.nan)
    result = annotation_design({"length": values}, {}, class_index=classes)
    assert result.names == ("length:missing",)
    np.testing.assert_array_equal(result.design[:, 0], np.isnan(values).astype(np.float64))
    prior = _prior(classes, result)
    # theta on the missing state moves exactly the missing rows' log prior variance against the observed ones'
    np.testing.assert_allclose(np.ptp(prior.scale_design[np.isnan(values), 0]), 0.0)
    assert prior.scale_design[np.isnan(values), 0][0] != prior.scale_design[~np.isnan(values), 0][0]


def test_a_binary_annotation_keeps_unknown_apart_from_false() -> None:
    """The audit's second failure case: 0/1 with missing values. Unknown is a third level, never filled as 0."""
    rng = np.random.default_rng(22)
    count = 600
    classes = rng.choice(2, size=count).astype(np.int64)
    values = np.where(rng.random(count) < 0.2, np.nan, (rng.random(count) < 0.4).astype(np.float64))
    result = annotation_design({"in_exon": values}, {}, class_index=classes)
    assert len(result.names) == 2 and all(name.startswith("in_exon:contrast") for name in result.names)
    # three levels, rows of one level share one row of the design, and the three rows differ
    levels = np.where(np.isnan(values), 2, values).astype(int)
    rows = [result.design[levels == level][0] for level in range(3)]
    for level in range(3):
        np.testing.assert_allclose(result.design[levels == level], np.broadcast_to(rows[level], (int(np.sum(levels == level)), 2)))
    assert not np.allclose(rows[0], rows[2]) and not np.allclose(rows[1], rows[2])


def test_a_factors_missing_code_is_its_own_level() -> None:
    rng = np.random.default_rng(23)
    codes = rng.choice(3, size=500).astype(np.int32)
    codes[rng.random(500) < 0.1] = -1
    result = annotation_design({"kind": codes}, {"kind": ("a", "b", "c")}, class_index=np.zeros(500, dtype=np.int64))
    assert len(result.names) == 3 and "kind:contrast(missing)" in result.names


def test_a_partly_missing_continuous_annotation_is_zero_on_its_missing_rows_in_every_numeric_column() -> None:
    rng = np.random.default_rng(24)
    values = np.where(rng.random(400) < 0.3, np.nan, rng.normal(size=400))
    result = annotation_design({"x": values}, {}, class_index=np.zeros(400, dtype=np.int64))
    numeric = [position for position, name in enumerate(result.names) if not name.endswith(":missing")]
    assert numeric and np.all(result.design[np.isnan(values)][:, numeric] == 0.0)
    assert "x:missing" in result.names


# ------------------------------------------------------------------ the roughness penalty (review F20)


def test_the_spline_penalty_is_the_exact_integrated_squared_second_derivative() -> None:
    rng = np.random.default_rng(31)
    values = rng.normal(size=500)
    knots, basis, penalty = spline_basis(values)
    coefficients = rng.normal(size=basis.shape[1])
    second = BSpline(knots, coefficients, 3).derivative(2)
    interior = np.unique(knots)
    integral = sum(quad(lambda x: second(x) ** 2, left, right)[0] for left, right in zip(interior[:-1], interior[1:]))
    np.testing.assert_allclose(coefficients @ penalty @ coefficients, integral, rtol=1e-10)
    # a local-support basis: at most degree + 1 nonzero values per row, summing to one
    assert np.max(np.count_nonzero(basis, axis=1)) <= 4
    np.testing.assert_allclose(basis.sum(axis=1), 1.0)


def test_the_spline_penalty_null_space_is_exactly_the_linear_functions() -> None:
    values = np.random.default_rng(32).normal(size=300)
    knots, _basis, penalty = spline_basis(values)
    count = penalty.shape[0]
    greville = np.array([knots[index + 1 : index + 4].mean() for index in range(count)])
    for coefficients in (np.ones(count), greville):
        assert abs(coefficients @ penalty @ coefficients) <= 1e-10 * np.linalg.norm(penalty)
    eigenvalues = np.linalg.eigvalsh(penalty)
    assert int(np.sum(eigenvalues > 1e-10 * eigenvalues[-1])) == count - 2


def test_the_penalty_is_a_property_of_the_function_not_of_the_basis() -> None:
    """The design's penalized columns are the basis on the penalty's eigenvectors: a function's penalty computed in
    those coordinates equals its integral of f''^2, whatever linear part it has (the linear column is free)."""
    rng = np.random.default_rng(33)
    values = rng.normal(size=400)
    result = annotation_design({"x": values}, {}, class_index=np.zeros(400, dtype=np.int64))
    (group,) = result.groups
    standardized = (values - values.mean()) / values.std()
    knots, basis, penalty = spline_basis(standardized)
    spline_columns = [column for column in group.columns if "spline" in result.names[column]]
    theta = rng.normal(size=len(spline_columns))
    # the design's spline columns are B U_+, so the function they make is B (U_+ theta); its roughness integral is
    # (U_+ theta)' S (U_+ theta), which the group's diagonal penalty must give
    eigenvalues, eigenvectors = np.linalg.eigh(penalty)
    rough = eigenvalues > 1e-12 * eigenvalues[-1]
    np.testing.assert_allclose(result.design[:, spline_columns], basis @ eigenvectors[:, rough], atol=1e-12)
    local = [list(group.columns).index(column) for column in spline_columns]
    coefficients = eigenvectors[:, rough] @ theta
    np.testing.assert_allclose(theta @ group.penalty[np.ix_(local, local)] @ theta, coefficients @ penalty @ coefficients, rtol=1e-10)


# ------------------------------------------------------------------ the frequency function and the level bases


def test_the_frequency_function_is_its_own_named_smooth_group() -> None:
    rng = np.random.default_rng(41)
    classes = rng.choice(2, size=300).astype(np.int64)
    log_variance = np.log(2.0 * rng.uniform(0.01, 0.5, 300))
    result = annotation_design(frequency_annotation(log_variance), {}, class_index=classes)
    (group,) = result.groups
    assert group.name == FREQUENCY
    assert f"{FREQUENCY}:linear" in result.names and any("spline" in name for name in result.names)


def test_the_level_basis_is_orthonormal_sums_to_zero_and_gathers_rows() -> None:
    for size in (2, 3, 7, 40):
        basis = _sum_to_zero_rows(np.arange(size), size)
        np.testing.assert_allclose(basis.T @ basis, np.eye(size - 1), atol=1e-14)
        np.testing.assert_allclose(basis.sum(axis=0), 0.0, atol=1e-14)
        np.testing.assert_allclose(basis @ basis.T, np.eye(size) - 1.0 / size, atol=1e-13)  # all of them
        rows = np.array([size - 1, 0, size // 2])
        np.testing.assert_array_equal(_sum_to_zero_rows(rows, size), basis[rows])


def test_a_factor_prior_does_not_depend_on_which_level_comes_first() -> None:
    """Exchangeable levels: relabelling the levels leaves the design's column space and the penalty's induced prior on
    the level effects, (I - 11'/L) / lambda, unchanged."""
    rng = np.random.default_rng(42)
    codes = rng.choice(4, size=400).astype(np.int32)
    first = annotation_design({"kind": codes}, {"kind": ("a", "b", "c", "d")}, class_index=np.zeros(400, dtype=np.int64))
    permutation = np.array([2, 0, 3, 1])
    second = annotation_design({"kind": permutation[codes].astype(np.int32)}, {"kind": ("c", "a", "d", "b")}, class_index=np.zeros(400, dtype=np.int64))
    # the prior covariance of the per-variant contributions D theta, theta ~ N(0, P^-1), is the same
    covariances = [design.design @ np.linalg.inv(design.groups[0].penalty) @ design.design.T for design in (first, second)]
    np.testing.assert_allclose(covariances[0], covariances[1], atol=1e-12)


def test_a_near_dependent_earlier_annotation_never_drops_a_later_independent_one():
    """The screen drops a column for what it adds to the columns before it, never a later annotation's columns for an
    earlier one's near-dependence: a length smooth observed on a few rows (its spline directions barely resolved) must
    leave every column of a distance smooth observed everywhere."""
    rng = np.random.default_rng(5)
    rows = 20_000
    length = np.full(rows, np.nan)
    length[:40] = rng.lognormal(5.0, 2.0, 40)
    distance = rng.uniform(0.0, 14.0, rows)
    design = annotation_design({"a_length": np.log1p(length), "b_distance": distance}, {}, class_index=np.zeros(rows, dtype=np.int64))
    distance_names = [name for name in design.names if name.startswith("b_distance:")]
    assert "b_distance:linear" in distance_names
    assert any(":spline" in name for name in distance_names)
    centred = design.design - design.design.mean(axis=0)
    eigenvalues = np.linalg.eigvalsh(centred.T @ centred)
    assert eigenvalues[0] > np.finfo(float).eps * rows * max(eigenvalues[-1], 1.0)


def test_a_point_mass_at_the_minimum_leaves_the_spline_its_interior_knots() -> None:
    # Most records are SNVs at length 1: every row quartile sits at the minimum, the distinct values' quartiles do not.
    lengths = np.concatenate([np.ones(9_000), np.arange(2, 50, dtype=np.float64), np.geomspace(50, 2e6, 1_000)])
    knots, _basis, _penalty = spline_basis(np.log(lengths))
    interior = knots[4:-4]
    assert interior.shape[0] == 3 and np.all((interior > 0.0) & (interior < np.log(2e6)))


def test_a_length_enters_on_its_log_scale() -> None:
    lengths = np.concatenate([np.ones(50), np.geomspace(50, 1e6, 50)])
    classes = np.zeros(lengths.shape[0], dtype=np.int64)
    from_lengths = annotation_design({"sv_length": lengths}, {}, class_index=classes)
    from_logs = annotation_design({"length_log": np.log(lengths)}, {}, class_index=classes)
    np.testing.assert_allclose(from_lengths.design, from_logs.design)
    with pytest.raises(ValueError, match="must be positive"):
        annotation_design({"sv_length": np.array([0.0, 1.0, 2.0])}, {}, class_index=np.zeros(3, dtype=np.int64))


_LABELS = ("snv", "deletion", "duplication", "insertion")
DUPLICATION_LENGTH = "duplication_log_length"


def _length_table(rng: np.random.Generator, sizes=(300, 400, 400, 400)):
    """Records by class: class 0 the SNVs, every one at length 1, the others log-uniform from 50 bp to 1 Mb."""
    classes = np.repeat(np.arange(len(sizes)), sizes).astype(np.int64)
    lengths = np.ones(classes.shape[0])
    for position in range(1, len(sizes)):
        rows = classes == position
        lengths[rows] = np.exp(rng.uniform(np.log(50.0), np.log(1e6), int(rows.sum())))
    return classes, lengths


def _draw_two():
    """Normal means whose log prior variance rises with log length in deletions and in six insertions and falls in
    duplications (+1 and -1 per standard deviation): each effect's cavity (its own likelihood), and the prior with a
    smooth of length and one more for the duplications alone, on the lattice the data derive."""
    rng = np.random.default_rng(56)
    classes, lengths = _length_table(rng, sizes=(200, 500, 500, 6))
    log_length = np.log(lengths)
    structural = classes > 0
    standardized = np.where(structural, (log_length - log_length[structural].mean()) / log_length[structural].std(), 0.0)
    slopes = np.array([0.0, 1.0, -1.0, 1.0])
    effects = rng.standard_normal(classes.shape[0]) * np.exp(0.5 * (np.log(0.01) + slopes[classes] * standardized))
    precision = rng.uniform(100.0, 800.0, classes.shape[0])
    cavity = Cavity(precision=precision, shift=precision * effects + np.sqrt(precision) * rng.standard_normal(classes.shape[0]))
    offset = np.zeros(classes.shape[0])
    nodes, floor, top = derived_lattice(cavity.precision, cavity.shift, offset, 1e-3)
    annotations = {"sv_length": lengths, DUPLICATION_LENGTH: np.where(classes == 2, log_length, np.nan)}
    design = annotation_design(annotations, {}, class_index=classes)
    prior = scale_mixture_prior(
        class_index=classes, log_variance_offset=offset, annotation_design=design.design, annotation_groups=design.groups,
        nodes=nodes, floor=floor, top=top,
    )
    return prior, cavity


def _released_duplications(prior, hyperparameters) -> bool:
    names = [block.name for block in prior.smoothing_blocks]
    return any(np.isfinite(weight) for name, weight in zip(names, hyperparameters.log_smoothing) if f"({DUPLICATION_LENGTH})" in name)


@pytest.mark.slow
def test_draw_two_releases_the_duplications_curve_within_the_least_memory_a_fit_works_in() -> None:
    """The duplications' own length curve is worth more than 100 nats on draw 2. The exact line integrals of its release
    need up to four open intervals a direction; charged as normalizers per variant and step (2 x 29 x 1,206 x 8 bytes an
    interval), a small budget refused every integral past its first round, so no weight had a certified value and the search
    kept them all at their edge. ``_lines`` holds only each step's class log densities whole, its variants in pieces of one
    size, and no fit gets less room than such a piece."""
    prior, cavity = _draw_two()
    base = without_annotations(prior)
    base_fit = hyper_step(base, initial_hyperparameters(base), cavity, INDEPENDENT_EFFECTS, HOST_PIECE_BYTES, 1.0 / 128.0)
    fit = hyper_step(prior, embed_hyperparameters(base, prior, base_fit.hyperparameters), cavity, INDEPENDENT_EFFECTS, HOST_PIECE_BYTES, 1.0 / 128.0)
    assert _released_duplications(prior, fit.hyperparameters)
    assert fit.evidence > base_fit.evidence + 100.0


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason=(
    "a plan holds every weight at infinity until x is polished, and one with nothing left to gain certifies all the same: both stages end before they "
    "have tried a weight at infinity, the annotated one at its first plan"
))
def test_the_nested_outer_loop_takes_the_release_its_polished_state_plans() -> None:
    """The fit's own route on draw 2 (``fit_hyperparameters``: the prior without annotations from its start, then the
    annotated prior from that fit with every group at its lambda = infinity edge), with the exact normal-means fixed
    point. Each stage's first plan predicts no gain from an unpolished state whose error clears it, so x polishes
    first, is found at its maximum, and the state is marked polished; a polished state's hyper step frees the edges
    an unpolished one holds, so its plan is a release. Read as the same plan made twice from one state, it ended both
    stages uncertified with every weight at its edge."""
    prior, cavity = _draw_two()
    base = without_annotations(prior)

    def fixed_points(model_prior):
        return lambda hyperparameters: [normal_means_point(model_prior, cavity, model, 1 << 28) for model in hyperparameters]

    (base_fit,) = fit_hyperparameters(base, [initial_hyperparameters(base)], fixed_points(base), 1 << 28, 1.0 / 128.0)
    start = embed_hyperparameters(base, prior, base_fit.hyperparameters)
    (fit,) = fit_hyperparameters(prior, [start], fixed_points(prior), 1 << 28, 1.0 / 128.0)
    assert base_fit.iterations >= 2 and fit.iterations >= 1
    assert _released_duplications(prior, fit.hyperparameters)


def test_the_fit_log_records_each_class_length_curve_by_decade() -> None:
    rng = np.random.default_rng(57)
    classes, lengths = _length_table(rng)
    result = annotation_design({"sv_length": lengths}, {}, class_index=classes)
    prior = _prior(classes, result)
    theta = rng.normal(size=prior.scale_size)
    record = smooth_shift_record(prior.scale_design, prior.annotation_groups, theta, "sv_length", classes, lengths, _LABELS)
    # the SNVs' one length has no curve; each other class has the mean shift of its members in each decade of length
    parts = dict(part.split(" [") for part in record.split("; "))
    assert sorted(parts) == ["deletion", "duplication", "insertion"]
    shift = prior.scale_design @ theta
    decade = np.floor(np.log10(lengths)).astype(int)
    for position, label in enumerate(_LABELS[1:], start=1):
        rows = classes == position
        expected = ", ".join(f"1e{value}: {shift[rows & (decade == value)].mean():+.3g}" for value in np.unique(decade[rows]))
        assert parts[label] == expected + "]"
    assert smooth_shift_record(prior.scale_design, prior.annotation_groups, theta, "absent", classes, lengths, _LABELS) == ""
    # a member with no length is in no decade
    unknown = lengths.copy()
    unknown[np.flatnonzero(classes == 1)[::2]] = np.nan
    rows = (classes == 1) & np.isfinite(unknown)
    parts = dict(part.split(" [") for part in smooth_shift_record(prior.scale_design, prior.annotation_groups, theta, "sv_length", classes, unknown, _LABELS).split("; "))
    assert parts["deletion"] == ", ".join(f"1e{value}: {shift[rows & (decade == value)].mean():+.3g}" for value in np.unique(decade[rows])) + "]"


def test_structural_records_are_long_or_symbolic_and_never_repeats() -> None:
    labels, index = ["snv", "deletion", "str_vntr_repeat", "inversion", "copy_number"], np.array([0, 1, 1, 2, 3, 4, 4])
    lengths = np.array([1.0, 49.0, 50.0, 400.0, np.nan, 40.0, 5_000.0])
    assert structural_records(labels, index, lengths).tolist() == [False, False, True, False, True, False, True]
    assert structural_records(labels, index, None).tolist() == [False, False, False, False, True, True, True]


def test_a_law_s_scale_has_the_stored_variance_and_its_frequency_the_true_genotype_s() -> None:
    variance, half = np.array([0.4, 0.02, 0.1, 0.1]), np.log([1.0, 1.0, 1.0, 0.5])
    structural, lengths = np.array([False, True, True, True]), np.array([1.0, 100.0, np.nan, 10_000.0])
    law = LawColumns.of(variance, half, structural, lengths, {}, {})
    own, scale = law.at(slice(None), variance)
    columns = own[:]
    assert law.names == ("frequency", "SV", "SV length")
    np.testing.assert_allclose(columns.mean(axis=0), 0.0, atol=1e-15)
    np.testing.assert_allclose(np.exp(scale).mean(), 1.0)
    # The last record is the third one's equal but for r^2 = .5: its true genotype varies twice as much, its stored one as much.
    true = np.array([0.4, 0.02, 0.1, 0.2])
    np.testing.assert_allclose(np.diff(columns[:, 0]), np.diff(np.log(true)))
    np.testing.assert_allclose(np.diff(scale), np.diff(np.log(variance) + FREQUENCY_SLOPE[0] * np.log(true)))
    # A length that isn't known is the mean of those that are.
    np.testing.assert_allclose(columns[:, 2], np.log([1.0, 0.1, 1.0, 10.0]), atol=1e-12)
    np.testing.assert_allclose(law.means, [np.log(true).mean(), 0.75, np.log(1000.0)])
    # A trait with fewer records has the same values for them, but for what its own people say of the variance, and all columns but the frequency are the very same array.
    rows, elsewhere = np.array([3, 1]), np.array([0, 2])
    some, its_scale = law.at(rows, variance[rows])
    assert some.others is own.others and some.shape == (4, 3) and not some.frequency[elsewhere].any() and not its_scale[elsewhere].any()
    np.testing.assert_array_equal(some[rows], columns[rows])
    np.testing.assert_array_equal(its_scale[rows], scale[rows])
    numbers = np.array([0.5, -1.0, 2.0])
    np.testing.assert_allclose((some @ numbers)[rows], columns[rows] @ numbers, rtol=1e-12)
    some, its_scale = law.at(rows, 2.0 * variance[rows])
    np.testing.assert_allclose(some[rows] - columns[rows], np.tile([np.log(2.0), 0.0, 0.0], (2, 1)), atol=1e-12)
    np.testing.assert_allclose(its_scale[rows] - scale[rows], (1.0 + FREQUENCY_SLOPE[0]) * np.log(2.0))


def test_a_learned_law_takes_a_store_s_annotations_as_they_are() -> None:
    count, no = 16, np.nan
    variance, structural = np.linspace(0.1, 0.4, count), np.arange(count) % 3 == 0
    distance = np.array([1e6, 3e6, no, 5e6, 2e6, no, 4e6, 9e6, 1e6, 6e6, 7e6, no, 2e6, 8e6, 3e6, 5e6])
    annotations = {
        "tissue": np.array([0, 1, 1, 1, 2, -1, 1, 0, 1, 1, 0, 2, 1, -1, 1, 1], dtype=np.int32), "distance": distance, "same_places": np.where(np.isnan(distance), no, 7.0),
        "twice": 2.0 * distance + 1.0, "constant": np.full(count, 0.1), "never_known": np.full(count, no), "sv_length": np.full(count, 60.0),
        "coding": (np.arange(count) == 1).astype(np.float64),
    }
    lengths = np.where(structural, np.arange(count) + 50.0, 1.0)
    legends = {"tissue": ("brain", "liver", "skin", "gut")}
    law = LawColumns.of(variance, np.zeros(count), structural, lengths, annotations, legends)
    names, columns = law.names, law.at(slice(None), variance)[0][:]
    # The liver is most common and no record is of the gut. What is missing in one annotation is missing in the others, and is said once.
    assert names == ("frequency", "SV", "SV length", "tissue brain", "tissue skin", "tissue missing", "distance", "distance missing", "coding")
    assert np.all(np.isfinite(columns))
    of = dict(zip(names, columns.T))
    np.testing.assert_allclose(of["tissue missing"], np.isin(np.arange(count), (5, 13)) - 2.0 / count)
    # A quantity counts in standard deviations of its known values, so its unit doesn't matter. A yes or no stays as it is, however rare.
    np.testing.assert_allclose(of["distance"], np.nan_to_num((distance - np.nanmean(distance)) / np.nanstd(distance)), atol=1e-12)
    place = names.index("distance")
    np.testing.assert_allclose([law.means[place], law.spreads[place]], [np.nanmean(distance), np.nanstd(distance)])
    np.testing.assert_array_equal(np.delete(law.spreads, place), 1.0)
    np.testing.assert_allclose(of["coding"], (np.arange(count) == 1) - 1.0 / count)
    in_megabases = LawColumns.of(variance, np.zeros(count), structural, lengths, {**annotations, "distance": 1e-6 * distance}, legends)
    np.testing.assert_allclose(in_megabases.at(slice(None), variance)[0][:], columns, atol=1e-12)
    np.testing.assert_allclose(of["distance missing"], np.isnan(distance) - 3.0 / count)
    assert len(names) <= most_law_columns(annotations, {"tissue": ("brain", "liver", "skin", "gut")})
    # All levels and missing values that can be are there.
    some, legend = {name: annotations[name] for name in ("tissue", "distance")}, {"tissue": ("brain", "liver", "skin")}
    assert len(LawColumns.of(variance, np.zeros(count), structural, lengths, some, legend).names) == most_law_columns(some, legend)
    # A trait whose records lack a level or a missing value has their columns all the same.
    rows = np.array([0, 7, 10, 1, 4, 12])
    np.testing.assert_array_equal(law.at(rows, variance[rows])[0][rows], columns[rows])
    assert np.ptp(columns[rows, names.index("tissue missing")]) == 0.0
    # A cohort without structural variants has their two columns all the same, so that a number stands at the same place in every law.
    law = LawColumns.of(variance, np.zeros(count), np.zeros(count, dtype=bool), lengths, {}, {})
    assert law.names == ("frequency", "SV", "SV length") and not law.others.any()

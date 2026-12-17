"""Saved fits as the start of another's mode search (``warm_seeds``): what a saved model gives, how it maps onto another fit's
members, and, on the synthetic store (``stores.trait_store``), that two arms given the same modes search alike."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from all_of_us.fit import _mode_seeds, _request_people
from sv_pgs import content_identity, fit_model, full_data_fit, warm_seeds
from sv_pgs.artifact import load_model, save_model
from sv_pgs.config import VariantClass
from sv_pgs.dosage_store import DosageStore, VARIANT_CLASSES, open_column, variant_column_directory, write_column
from sv_pgs.draw_laws import ProductMixtureDraws
from sv_pgs.fast_scoring import ScoringPlan, score_genetic
from sv_pgs.full_data_fit import _FullDataMeanField
from sv_pgs.scale_mixture import AnnotationGroup, MixtureHyperparameters, class_log_density, log_scale, scale_mixture_prior
from sv_pgs.tilted_laws import Cavity, tilted_moments
from sv_pgs.warm_seeds import Seed, read_seeds, start_components
from tests.budgets import cpu_budget
from tests.stores import trait_request, trait_store

_WORKING_BYTES = 1 << 26
_CHROMOSOMES = (("chr21", 180), ("chr22", 140))
"""``stores.trait_store``'s chromosomes and their record counts, in store order."""


def _prior(classes: np.ndarray, nodes: np.ndarray) -> object:
    """A prior over ``classes`` with one annotation column, on ``nodes``."""
    design = np.random.default_rng(3).standard_normal((classes.shape[0], 1))
    return scale_mixture_prior(
        class_index=classes, log_variance_offset=np.zeros(classes.shape[0]), annotation_design=design,
        annotation_groups=(AnnotationGroup(columns=np.array([0]), penalty=np.eye(1)),), nodes=nodes, floor=float(nodes[0]) - 1.0, top=float(nodes[-1]),
    )


def _hyperparameters(prior) -> MixtureHyperparameters:
    generator = np.random.default_rng(5)
    return MixtureHyperparameters(
        coefficients=0.3 * generator.standard_normal(prior.coefficient_size), log_smoothing=np.linspace(-1.0, 1.0, len(prior.smoothing_blocks)),
    )


def _seed(**changes) -> Seed:
    """A seed of twelve members and two components."""
    return Seed(**({
        "source": "saved", "model_name": "trait/fold0", "digest": "own", "store_rows": _ROWS, "signed_scales": np.ones(12),
        "components": np.ones((2, 12)), "noises": np.array([0.7, 0.8]), "levels": np.zeros(2), "weights": np.array([0.5, 0.5]),
    } | changes))


_NODES = np.linspace(np.log(1e-5), np.log(0.5), 9)
_ROWS = np.arange(0, 24, 2, dtype=np.int64)
"""Twelve members, every other store row of 30; every third is of class 1."""
_CLASSES = (np.arange(12) % 3 == 1).astype(np.int64)


def test_a_component_s_mean_is_its_fixed_point_s() -> None:
    """``component_mean`` against the prior's own tilted moments at the component's natural parameters, a tile of rows at a time."""
    prior = _prior(_CLASSES, _NODES)
    hyperparameters = _hyperparameters(prior)
    generator = np.random.default_rng(11)
    shift, omega = generator.standard_normal((2, 12)) * 3.0, generator.uniform(10.0, 400.0, (2, 12))
    law = ProductMixtureDraws(
        class_index=np.asarray(prior.class_index, dtype=np.int64), log_scale=log_scale(prior, hyperparameters.coefficients),
        log_density=class_log_density(prior, hyperparameters.coefficients), log_variance_grid=np.asarray(prior.log_variance_grid, dtype=np.float64),
        shift=shift, omega=omega, weights=np.array([[0.25], [0.75]]), place=np.zeros(12, dtype=np.int64), key=(1, 2), draw_count=4,
    )
    for component in range(2):
        expected = tilted_moments(prior, hyperparameters, Cavity(precision=omega[component], shift=shift[component]), _WORKING_BYTES, np).mean
        # Five rows a tile: the same means.
        for working_bytes in (_WORKING_BYTES, 5 * (law.tile_row_bytes() + 8 * law.shape[1])):
            np.testing.assert_allclose(warm_seeds.component_mean(law, working_bytes, component), expected, rtol=1e-12, atol=1e-15)


def test_a_saved_law_gives_each_component_its_own_noise() -> None:
    """omega_c is the members' squares over sigma_c^2, and a fit saves the mixture's noise sum_c w_c sigma_c^2: 0.516 for
    components of 0.50 and 0.54 at weights 0.6 and 0.4. A third one has no weight anywhere."""
    prior = _prior(_CLASSES, _NODES)
    hyperparameters = _hyperparameters(prior)
    squares, noises = np.random.default_rng(11).uniform(10.0, 400.0, 12), np.array([0.50, 0.54, 0.50])
    law = ProductMixtureDraws(
        class_index=np.asarray(prior.class_index, dtype=np.int64), log_scale=log_scale(prior, hyperparameters.coefficients),
        log_density=class_log_density(prior, hyperparameters.coefficients), log_variance_grid=np.asarray(prior.log_variance_grid, dtype=np.float64),
        shift=np.zeros((3, 12)), omega=squares / noises[:, None], weights=np.array([[0.6], [0.4], [0.0]]), place=np.zeros(12, dtype=np.int64), key=(1, 2), draw_count=4,
    )
    np.testing.assert_allclose(warm_seeds.component_noises(law, 0.516), noises, rtol=1e-12)
    np.testing.assert_array_equal(warm_seeds.component_levels(law), np.zeros(3))
    several = dataclasses.replace(
        law, log_scale=np.stack([law.log_scale, law.log_scale - 0.7]), log_density=np.stack([law.log_density] * 2), prior=np.array([0, 0, 1]),
        shares=np.array([0.5, 0.5]), place=np.zeros((2, 12), dtype=np.int64),
    )
    np.testing.assert_allclose(warm_seeds.component_levels(several), [0.0, 0.0, -0.7], rtol=1e-12, atol=1e-15)


def test_components_read_on_threads_are_the_bits_read_one_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """``component_means`` reads several components at once, each the same call as alone, so the same bits. Its threads
    are as many as the host bytes hold of one call's node-wide intermediates, at most the CPUs, and one where the host
    bytes hold one call or none."""
    generator = np.random.default_rng(13)
    members, nodes, count = 5000, 40, 6
    log_density = generator.standard_normal((3, nodes))
    law = ProductMixtureDraws(
        class_index=generator.integers(0, 3, members), log_scale=generator.normal(-9.0, 1.0, members),
        log_density=log_density - np.log(np.exp(log_density).sum(axis=1, keepdims=True)), log_variance_grid=np.linspace(-6.0, 4.0, nodes),
        shift=generator.standard_normal((count, members)) * 3.0, omega=generator.uniform(10.0, 4000.0, (count, members)),
        weights=np.full((count, 1), 1.0 / count), place=np.zeros(members, dtype=np.int64), key=(1, 2), draw_count=4,
    )
    working = 700 * (law.tile_row_bytes() + 8 * law.shape[1])
    alone = np.stack([warm_seeds.component_mean(law, working, component) for component in range(count)])
    workers = []

    class Pool(warm_seeds.ThreadPoolExecutor):
        def __init__(self, max_workers: int) -> None:
            workers.append(max_workers)
            super().__init__(max_workers)

    monkeypatch.setattr(warm_seeds, "ThreadPoolExecutor", Pool)
    per_call = 700 * nodes * warm_seeds._ROW_INTERMEDIATES * 8
    assert warm_seeds.component_means(law, working, host_bytes=4 * per_call + 1, cpu_threads=8).tobytes() == alone.tobytes()
    assert workers == [4]
    assert warm_seeds.component_means(law, working, host_bytes=10**12, cpu_threads=3).tobytes() == alone.tobytes()
    assert workers == [4, 3]
    for host_bytes in (per_call, 0):
        assert warm_seeds.component_means(law, working, host_bytes=host_bytes, cpu_threads=8).tobytes() == alone.tobytes()
    assert workers == [4, 3]


@pytest.mark.parametrize(("changes", "named"), [
    ({"store_rows": _ROWS[::-1].copy()}, "sorted"), ({"signed_scales": -np.ones(12)}, "scales must be positive"),
    ({"components": np.full((2, 12), np.nan)}, "mixture components"), ({"components": np.ones((2, 11))}, "mixture components"),
    ({"noises": np.ones(1)}, "positive noise variance"), ({"noises": np.array([0.7, 0.0])}, "positive noise variance"), ({"weights": np.ones(3)}, "weights"),
    ({"levels": np.zeros(3)}, "level"),
])
def test_a_seed_is_checked_when_it_is_made(changes: dict, named: str) -> None:
    with pytest.raises(ValueError, match=named):
        _seed(**changes)


def test_a_search_starts_from_each_seed_s_main_fixed_point_and_the_components_a_draw_would_represent() -> None:
    """Of each seed its main fixed point and every other component of weight at least 1/K, a member's raw effect kept, one the seed
    did not fit at zero, one this fit dropped left out. A seed given twice starts once."""
    scales, states = np.linspace(0.5, 1.5, 12), np.random.default_rng(11).standard_normal((4, 12))
    seed = _seed(signed_scales=scales, components=states, noises=np.array([0.7, 0.8, 0.9, 1.0]), levels=np.array([0.0, -0.7, 0.7, 1.4]), weights=np.array([1e-21, 0.97, 0.02, 0.01]))
    # This fit's members: the seed's first ten (every other row up to 18) and two it never fitted (rows 25 and 27).
    members = np.concatenate([_ROWS[:10], np.array([25, 27])])
    fit_scales = np.linspace(1.0, 2.0, 12)
    components, noises, levels = start_components([seed, seed], members, fit_scales, 30, 64)
    # Components 0 (the main fixed point, whatever its weight), 1 and 2 (weights at least 1/64); 3 is lighter.
    assert components.shape == (3, 12)
    np.testing.assert_array_equal(noises, [0.7, 0.8, 0.9])
    np.testing.assert_array_equal(levels, [0.0, -0.7, 0.7])
    np.testing.assert_allclose(components[:, :10], states[:3, :10] * fit_scales[:10] / scales[:10], rtol=1e-15)
    np.testing.assert_array_equal(components[:, 10:], 0.0)
    # Another model of the same saved fit comes after the first seed's starts.
    other = _seed(model_name="trait/fold1", signed_scales=scales, components=states[3:], noises=np.array([0.6]), levels=np.zeros(1), weights=np.ones(1))
    components, noises, _levels = start_components([seed, other], members, fit_scales, 30, 64)
    assert components.shape == (4, 12) and noises[-1] == 0.6
    np.testing.assert_allclose(components[3, :10], states[3, :10] * fit_scales[:10] / scales[:10], rtol=1e-15)
    # A seed of a larger store names rows this one lacks: no start, and none at all where it is the only seed.
    components, noises, levels = start_components([seed], members, fit_scales, 20, 64)
    assert components.shape == (0, 12) and noises.shape == levels.shape == (0,)


@pytest.fixture(scope="module")
def arms(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """The synthetic store with every eighth record a deletion (its structural records), and each arm's cold fit of one
    trait, saved: snv_indel leaves the deletions out (log reliability -inf), with_sv fits every record."""
    root = tmp_path_factory.mktemp("arms")
    _unused, covariate, targets, genetic = trait_store(root / "store", 7)
    structural = np.arange(sum(count for _name, count in _CHROMOSOMES)) % 8 == 3
    start = 0
    for chromosome, count in _CHROMOSOMES:
        directory = variant_column_directory(root / "store", chromosome, "variant_class")
        stored, attributes = open_column(directory)
        write_column(directory, np.where(structural[start : start + count], VARIANT_CLASSES.index(VariantClass.DELETION), stored).astype(stored.dtype), attributes)
        start += count
    store = DosageStore.open(root / "store")
    assert np.array_equal(np.asarray(store.variant_table.variant_class) != 0, structural)
    offsets = {"snv_indel": np.where(structural, -np.inf, 0.0), "with_sv": np.zeros(structural.shape[0])}
    training = np.arange(store.n_samples) < store.n_samples * 4 // 5
    fits = {}
    for arm, offset in offsets.items():
        fits[arm] = fit_model.fit(trait_request(store, covariate, targets, training, root / "work" / arm, log_variance_offset=offset))
        save_model(root / "models" / arm / "trait", fits[arm])
    return SimpleNamespace(
        root=root, store=store, covariate=covariate, targets=targets, genetic=genetic, training=training, offsets=offsets, fits=fits,
    )


def _request(arms: SimpleNamespace, arm: str, work: str, **changes) -> fit_model.FitRequest:
    """``arm``'s fit of the arms' trait, in its own folder ``work``."""
    return trait_request(
        arms.store, arms.covariate, arms.targets, arms.training, arms.root / "work" / work, log_variance_offset=arms.offsets[arm], **changes,
    )


def _held_out_scores(arms: SimpleNamespace, model) -> np.ndarray:
    return score_genetic(arms.store, ScoringPlan.from_models(list(model.scoring)), cpu_budget()).means[~arms.training, 0]


def test_a_saved_model_is_a_seed_of_its_mean_field_model(arms: SimpleNamespace) -> None:
    saved = load_model(arms.root / "models" / "with_sv" / "trait")
    (seed,) = read_seeds(arms.root / "models" / "with_sv" / "trait", _WORKING_BYTES).values()
    scoring, law = saved.scoring[0], saved.scoring[0].posterior_draws
    np.testing.assert_array_equal(seed.store_rows, scoring.store_rows)
    assert seed.model_name == "trait/fold0"
    # The saved file's digest, for the fit's identity, and the mode mixture's components.
    assert seed.digest == hashlib.sha256((arms.root / "models" / "with_sv" / "trait" / "model.json").read_bytes()).hexdigest()
    count = int(saved.certificate["mixture_components"][0])
    assert seed.components.shape == (count, seed.store_rows.shape[0]) and np.all(seed.noises > 0.0)
    # The scorer's coefficients are the mixture's, each member's at its place, and the seed's weights are averages over the members.
    np.testing.assert_allclose(np.sum(law.weights[:, law.place] * seed.components, axis=0), scoring.coefficients, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(seed.weights, law.weights[:, law.place].mean(axis=1), rtol=1e-12)
    assert seed.weights @ seed.noises == pytest.approx(float(saved.noise_variance[0]), rel=1e-12)
    # A directory that is no whole saved model is no seed (its reason logged), never an error.
    broken = arms.root / "broken"
    shutil.copytree(arms.root / "models" / "with_sv" / "trait", broken)
    (broken / "arrays.npz").unlink()
    assert read_seeds(broken, _WORKING_BYTES) == {}


def test_a_saved_model_read_through_the_mounted_bucket_is_a_seed(arms: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """A round's mode seeds are read from the earlier run's model through the job's gcsfuse mount of the ops bucket
    (/mnt/disks/ops, ``content_identity.GCS_MOUNTS``), where ``content_identity.file_digest`` is the object's
    generation. The model's checksum is of its bytes, written on the saving job's own disk and checked on the mount
    alike, so the model is a seed and no object's metadata is asked for; a damaged copy is passed over for the next."""
    mount = (arms.root / "ops").resolve()
    saved = arms.root / "models" / "with_sv" / "trait"
    good = mount / "svpgs" / "base" / "run" / "fit" / "models" / "with_sv" / "trait"
    damaged = mount / "svpgs" / "other" / "run" / "fit" / "models" / "with_sv" / "trait"
    for target in (good, damaged):
        shutil.copytree(saved, target)
    content = bytearray((damaged / "arrays.npz").read_bytes())
    content[len(content) // 2] ^= 0xFF
    (damaged / "arrays.npz").write_bytes(bytes(content))
    asked: list[str] = []
    blob = SimpleNamespace(generation=1, size=len(content), crc32c="AAAAAA==")
    client = SimpleNamespace(bucket=lambda bucket, user_project=None: SimpleNamespace(get_blob=lambda name: asked.append(name) or blob))
    monkeypatch.setattr(content_identity, "_storage_client", lambda: client)
    monkeypatch.setenv(content_identity.GCS_MOUNTS, json.dumps({str(mount): "gs://ops-bucket"}))
    metadata = json.loads((good / "model.json").read_text())
    assert metadata["arrays_sha256"] == hashlib.sha256((good / "arrays.npz").read_bytes()).hexdigest()
    assert read_seeds(good, _WORKING_BYTES) and read_seeds(damaged, _WORKING_BYTES) == {}
    run = SimpleNamespace(config=SimpleNamespace(mode_seed_models=(str(mount / "svpgs" / "*" / "run" / "fit*" / "models" / "{arm}" / "{trait}"),)), budget=cpu_budget())
    cohort = SimpleNamespace(trait_names=("trait",), trait_models=lambda trait: np.array([0]))
    request = _request(arms, "with_sv", "unused")
    ((seed,),) = _mode_seeds(run, cohort, arms.store, request, "with_sv")
    assert seed.source == str(good) and asked == []


def _seeded_fit(arms: SimpleNamespace, arm: str, monkeypatch: pytest.MonkeyPatch, **request) -> tuple:
    """``arm``'s fit with ``request``'s mode search: the model, the mode mixture's log
    lines and the seed of each random order it solved."""
    lines: list[str] = []
    monkeypatch.setattr(full_data_fit, "log", lines.append)
    orders: list[int] = []

    class Ordered(_FullDataMeanField):
        def __init__(self, *arguments, **keywords) -> None:
            super().__init__(*arguments, **keywords)
            if keywords.get("order_seed") is not None:
                orders.append(keywords["order_seed"])

    monkeypatch.setattr(full_data_fit, "_FullDataMeanField", Ordered)
    model = fit_model.fit(_request(arms, arm, f"{arm}_{len(list((arms.root / 'work').iterdir()))}", **request))
    return model, [line for line in lines if line.startswith("mode mixture:")], orders


def test_both_arms_search_their_modes_from_both_arms_saved_modes_alike(arms: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """The matched comparison's seeded search: both arms' mode searches start from both arms' saved modes, solve every one of them,
    then the ridge start and the same two random orders. Each arm keeps the modes its own evidence weighs. The with_sv arm reaches its first fit."""
    saved = {arm: tuple(read_seeds(arms.root / "models" / arm / "trait", _WORKING_BYTES).values()) for arm in ("snv_indel", "with_sv")}
    modes = ((*saved["snv_indel"], *saved["with_sv"]),)
    starts = start_components(modes[0], arms.fits["with_sv"].scoring[0].store_rows, np.ones(arms.fits["with_sv"].scoring[0].store_rows.shape[0]), 10**6, fit_model.DRAW_COUNT)[0].shape[0]
    found = {}
    for arm in ("snv_indel", "with_sv"):
        model, lines, orders = _seeded_fit(arms, arm, monkeypatch, mode_seeds=modes, mode_orders=2)
        found[arm] = model
        print(f"seeded search: {arm}: {lines}")
        assert sum(": start component " in line for line in lines) == starts
        assert sorted(set(orders)) == [1, 2]
        assert int(model.certificate["budget_unresolved"][0]) == 0
    assert np.corrcoef(_held_out_scores(arms, found["with_sv"]), _held_out_scores(arms, arms.fits["with_sv"]))[0, 1] > 0.99
    # The mode seeds name the fit: other starts or orders are another fit.
    request = _request(arms, "with_sv", "unused")
    names = {
        fit_model.fit_identity(dataclasses.replace(request, **changes), "store").get("modes")
        for changes in ({}, {"mode_orders": 2}, {"mode_orders": 3}, {"mode_orders": 2, "mode_seeds": modes}, {"mode_orders": 2, "mode_seeds": (modes[0][:1],)})
    }
    assert len(names) == 5 and None in names
    for wrong in ({"mode_seeds": modes}, {"mode_orders": fit_model.DRAW_COUNT + 1}, {"mode_orders": True}, {"mode_orders": 1, "mode_seeds": (modes[0], modes[0])}):
        with pytest.raises(ValueError, match="mode_"):
            dataclasses.replace(request, **wrong)


def test_a_seeded_search_with_no_start_is_the_main_fixed_point_and_the_ridge_start(arms: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cold fit with ``mode_orders`` 0 and no mode seed: its search is its main fixed point and the ridge start, no
    random order."""
    model, lines, orders = _seeded_fit(arms, "snv_indel", monkeypatch, mode_orders=0)
    assert orders == []
    assert int(model.certificate["budget_unresolved"][0]) == 0
    assert np.corrcoef(_held_out_scores(arms, model), _held_out_scores(arms, arms.fits["snv_indel"]))[0, 1] > 0.99


def test_the_fit_step_gives_every_model_both_arms_saved_models_as_mode_seeds(arms: SimpleNamespace) -> None:
    """``_mode_seeds``: every saved model the patterns find for the trait (both arms', named explicitly), in path order,
    one of another store's sites passed over, and none at all where no pattern is configured; both arms get the same."""
    mirror = arms.root / "mode_mirror"
    for arm in ("snv_indel", "with_sv"):
        shutil.copytree(arms.root / "models" / arm / "trait", mirror / "a" / "models" / arm / "trait")
    shutil.copytree(arms.root / "models" / "with_sv" / "trait", mirror / "b" / "models" / "with_sv" / "trait")
    metadata = json.loads((mirror / "b" / "models" / "with_sv" / "trait" / "model.json").read_text())
    metadata["provenance"]["sites_digest"] = "another store"
    (mirror / "b" / "models" / "with_sv" / "trait" / "model.json").write_text(json.dumps(metadata))
    patterns = tuple(str(mirror / "*" / "models" / arm / "{trait}") for arm in ("snv_indel", "with_sv"))
    run = SimpleNamespace(config=SimpleNamespace(mode_seed_models=patterns), budget=cpu_budget())
    cohort = SimpleNamespace(trait_names=("trait",), trait_models=lambda trait: np.array([0]))
    request = _request(arms, "with_sv", "unused")
    found = {arm: _mode_seeds(run, cohort, arms.store, request, arm) for arm in ("snv_indel", "with_sv")}
    assert [[seed.digest for seed in entry] for entry in found["snv_indel"]] == [[seed.digest for seed in entry] for entry in found["with_sv"]]
    ((first, second),) = found["with_sv"]
    assert (first.source, second.source) == tuple(str(mirror / "a" / "models" / arm / "trait") for arm in ("snv_indel", "with_sv"))
    assert _mode_seeds(SimpleNamespace(config=SimpleNamespace(mode_seed_models=()), budget=cpu_budget()), cohort, arms.store, request, "with_sv") is None


def test_a_seed_must_hold_the_models_name_and_be_trained_on_its_training_people_alone(arms: SimpleNamespace) -> None:
    """``_seed_compatible``: a saved model whose fit trained on other people and one without this model's name (a released
    or another fold's model, which could hold the outcomes of the people this model is tested on) seed no mode search."""
    mirror = arms.root / "provenance_mirror"
    saved = arms.root / "models" / "with_sv" / "trait"
    places = {name: mirror / name / "models" / "with_sv" / "trait" for name in ("own", "other_name", "other_people")}
    for target in places.values():
        shutil.copytree(saved, target)
    for key, change in (("other_name", lambda metadata: metadata.update(model_names=["trait/all_rows"])),
                        ("other_people", lambda metadata: metadata["provenance"].update(cohort_digest="every person"))):
        metadata = json.loads((places[key] / "model.json").read_text())
        change(metadata)
        (places[key] / "model.json").write_text(json.dumps(metadata))
    cohort = SimpleNamespace(trait_names=("trait",), trait_models=lambda trait: np.array([0]))
    request = _request(arms, "with_sv", "unused")
    assert load_model(saved).provenance.cohort_digest == _request_people(request, 0)
    pattern = str(mirror / "*" / "models" / "{arm}" / "{trait}")
    run = SimpleNamespace(config=SimpleNamespace(mode_seed_models=(pattern,)), budget=cpu_budget())
    ((only,),) = _mode_seeds(run, cohort, arms.store, request, "with_sv")
    assert only.source == str(places["own"])
    places["own"].rename(arms.root / "provenance_gone")  # its arrays are still mapped, and a network's file system deletes no open file
    assert _mode_seeds(run, cohort, arms.store, request, "with_sv") == ((),)

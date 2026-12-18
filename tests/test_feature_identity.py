"""A store's variants are known by their exact alleles (``sv_pgs.finished``), so a model scores only the records it was fitted on."""
import json

import numpy as np
import pytest

from sv_pgs.artifact import predict
from sv_pgs.config import InputError
from sv_pgs.dosage_store import DosageStore
from sv_pgs.finished import IDENTITY_FILE, chromosome_identity
from sv_pgs.genotype_files import SITES_FILE
from sv_pgs.other_records import carried_over
from tests.budgets import cpu_budget
from tests.test_artifact import _model
from tests.stores import write_store


def test_exact_feature_identity_disambiguates_equal_length_and_symbolic_alleles():
    args = dict(genome_build='GRCh38', chromosome='chr1', positions=[101], refs=['A'], alts=['C'],
                identifiers=['v1'], ends=[None], sv_types=[None], sv_lengths=[np.nan], codes_per_unit=[127], value_origin=[0])
    reference = chromosome_identity(**args)
    for change in (dict(alts=['G']), dict(refs=['C'], alts=['A']), dict(genome_build='GRCh37'),
                   dict(codes_per_unit=[100]), dict(value_origin=[1]), dict(identifiers=['v2'])):
        assert chromosome_identity(**(args | change)) != reference
    sv = args | dict(alts=['<DEL>'], ends=[501], sv_types=['DEL'], sv_lengths=[400])
    assert chromosome_identity(**sv) != chromosome_identity(**(sv | dict(ends=[601])))


def test_portable_layout_accepts_new_people_but_refuses_wrong_equal_length_allele(tmp_path):
    first, second = tmp_path / 'train', tmp_path / 'new_people'
    rng = np.random.default_rng(44)
    for root in (first, second):
        write_store(root, [{'chr22': rng.integers(0, 2001, size=(30, 40))}])
    with DosageStore.open(first) as store:
        positions = store.variant_table.position.tolist()
    args = dict(genome_build='GRCh38', chromosome='chr22', positions=positions, refs=['A'] * 30,
                alts=['C'] * 30, identifiers=[str(i) for i in range(30)], ends=[None] * 30,
                sv_types=[None] * 30, sv_lengths=[np.nan] * 30, codes_per_unit=[127] * 30, value_origin=[0] * 30)
    for root in (first, second):
        (root / IDENTITY_FILE).write_text(json.dumps({'chr22': chromosome_identity(**args)}))
    model = _model(rng, first)
    with DosageStore.open(second) as store:
        assert np.isfinite(predict(model, store, np.arange(4), np.zeros((4, 2)), cpu_budget()).linear_predictor).all()
    args['alts'][0] = 'G'
    (second / IDENTITY_FILE).write_text(json.dumps({'chr22': chromosome_identity(**args)}))
    with DosageStore.open(second) as store, pytest.raises(ValueError, match='variant layout'):
        predict(model, store, np.arange(4), np.zeros((4, 2)), cpu_budget())


def test_a_model_of_a_store_without_alleles_scores_that_store_and_no_other(tmp_path):
    rng, people = np.random.default_rng(45), (np.arange(4), np.zeros((4, 2)))
    for name in ('train', 'new_people'):
        write_store(tmp_path / name, [{'chr22': rng.integers(0, 2001, size=(30, 40))}])
    (tmp_path / 'train' / IDENTITY_FILE).unlink()
    model = _model(rng, tmp_path / 'train')
    with DosageStore.open(tmp_path / 'train') as store:
        assert np.isfinite(predict(model, store, *people, cpu_budget()).linear_predictor).all()
        assert carried_over(model, tmp_path / 'train' / SITES_FILE, store, tmp_path / 'train' / SITES_FILE, None) == (model, [])
    with DosageStore.open(tmp_path / 'new_people') as store, pytest.raises(InputError, match='fit again'):
        carried_over(model, tmp_path / 'train' / SITES_FILE, store, tmp_path / 'new_people' / SITES_FILE, None)
    (tmp_path / 'new_people' / IDENTITY_FILE).unlink()
    with DosageStore.open(tmp_path / 'new_people') as store, pytest.raises(InputError, match='fit again'):
        predict(model, store, *people, cpu_budget())

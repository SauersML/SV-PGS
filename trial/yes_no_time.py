"""Time per visit and chain for whole reads of yes/no traits beside a measured one's, and the chains' averages, for the package on the path.

    python -m trial.yes_no_time NAME FILE [--small]   times and keeps the averages in FILE
    python -m trial.yes_no_time compare A B      whether two such files have the same means and mean squares

1,024 linked records of 20,000 made-up people (mosaics of 400 founders, a third of the records new alleles of a few), diseases that .5, 1, 3 and 20 % have, eight chains a thread, ten passes a read. --small uses 2,000 people and 128 records for a smoke run.
The timed reads include genotype products and draws at fixed weights, not learning the law or a full fit."""
import sys
import time

import numpy as np

if sys.argv[1] == "compare":
    one, other = (np.load(name) for name in sys.argv[2:4])
    for case in one.files:
        said = []
        for a, b in zip(one[case], other[case]):
            error = np.sqrt(a.var(axis=0, ddof=1) / len(a) + b.var(axis=0, ddof=1) / len(b))
            away = (a.mean(axis=0) - b.mean(axis=0)) / np.where(error > 0.0, error, np.inf)
            said.append(f"{np.mean(away**2):.3f} (largest {np.abs(away).max():.1f})")
        print(f"SAME {case}: mean square of the differences in standard errors, means {said[0]}, mean squares {said[1]}; 1.02 for the same law", flush=True)
    raise SystemExit

import numba

from sv_pgs import effect_law, piece_chains
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.covariates import Adjusted, covariate_whitener
from sv_pgs.side_by_side import DualTileSource
from sv_pgs.piece_chains import Model, PieceChains
from sv_pgs.piece_sweeps import Pieces
from sv_pgs.visits import SUMS, Law
from sv_pgs.yes_no_chains import YesNoChains
from sv_pgs.yes_no_terms import about

PEOPLE, RECORDS, PASSES, READS, HERITABILITY = 20_000, 1_024, 10, 60, 0.05
if "--small" in sys.argv[3:]:
    PEOPLE, RECORDS, PASSES, READS = 2_000, 128, 5, 40
threads = numba.get_num_threads()
CHAINS, seconds = 8 * threads, []


class Source(DualTileSource):
    pass


rng = np.random.default_rng(1)
frequency = np.exp(rng.uniform(np.log(0.005), np.log(0.5), RECORDS))
founders = rng.random((RECORDS, 400)) < frequency[:, None]
alleles = np.zeros((RECORDS, PEOPLE), dtype=np.int8)
for _copy in range(2):
    switch = rng.random((RECORDS, PEOPLE)) < 1.0 / 100.0
    switch[0] = True
    copied = np.zeros(PEOPLE, dtype=np.int64)
    for record in range(RECORDS):
        copied = np.where(switch[record], rng.integers(0, 400, PEOPLE), copied)
        alleles[record] += founders[record, copied]
new = rng.random(RECORDS) < 1.0 / 3.0
alleles[new] = rng.random((int(new.sum()), PEOPLE)) < np.exp(rng.uniform(np.log(3e-4), np.log(5e-3), int(new.sum())))[:, None]
codes = (np.minimum(alleles, 2).astype(np.int16) * 127 - 127).astype(np.int8)
codes[codes.std(axis=1) == 0.0, 0] = 0
means, scales = codes.mean(axis=1), codes.std(axis=1)
tile = CodeBlockTile(codes, means, scales, np, 1 << 24)
covariates = np.column_stack([np.ones(PEOPLE), rng.standard_normal(PEOPLE)])
acting = np.concatenate([rng.choice(np.flatnonzero(new), 5, replace=False), rng.choice(np.flatnonzero(~new), 10, replace=False)])
genetic = rng.normal(0.0, np.sqrt(HERITABILITY / 15), 15) @ ((codes[acting] - means[acting][:, None]) / scales[acting][:, None])
noise, kept, adjusted, everybody = rng.standard_normal(PEOPLE), {}, Adjusted.alone(covariates), np.ones(PEOPLE, dtype=bool)
print(f"{sys.argv[1]}: {threads} threads, {CHAINS} chains", flush=True)
for start in ("few", "wide"):
    told = effect_law.nodes_of(effect_law.start(start, HERITABILITY / RECORDS, 0), np.zeros((RECORDS, 0)), np.zeros(RECORDS))
    law, measured = Law(told.log_weight[None], told.log_variance[None], told.log_scale, acting=told.acting, acts=told.acts, rates=told.rates, stretches=told.stretches), np.nan
    for cases in (None, 0.005, 0.01, 0.03, 0.2):
        if cases is None:
            whitener, target = covariate_whitener(np, covariates), genetic + noise
            whitened = covariates @ whitener
            model = Model(adjusted, np.ones(PEOPLE), target - whitened @ (whitened.T @ target), whitener, np.full(RECORDS, float(PEOPLE)), law)
        else:
            liability = 2.0 * genetic + noise
            labels = (liability > np.quantile(liability, 1.0 - cases)).astype(np.float64)
            model = Model.yes_no(adjusted, about(labels, covariates, np.zeros(PEOPLE), everybody), law)
        each = np.arange(CHAINS)
        sampler = PieceChains if cases is None else YesNoChains
        chains = sampler(
            Source(), Pieces([np.arange(RECORDS)]), np.arange(RECORDS), np.ones(RECORDS), {0: model}, names=np.column_stack([0 * each, each]), sets=each, passes=PASSES, seed=1, numbers=law.rates.shape[0],
        )
        for turn in range(READS):
            if turn == READS // 4:
                seconds.clear()
                chains.restart()
            began = time.perf_counter()
            work = piece_chains.one_read(chains._source, [(chains, np.ones(CHAINS), None, None)])
            work.block(0, RECORDS, tile, {}, {})
            work.answers()
            seconds.append(time.perf_counter() - began)
            if isinstance(chains, YesNoChains) and turn in (3, 7):
                odds = chains.predictors(0)
                chains.write_about(0, about(labels, covariates, odds.mean(axis=0), everybody, float(odds.var(axis=0, ddof=1).mean())))
        ns, says = 1e9 * np.median(seconds) * threads / (CHAINS * RECORDS * PASSES), "measured" if cases is None else f"{100.0 * cases:g} % cases"
        measured = ns if cases is None else measured
        averages = chains.averages()
        moment = averages[:, SUMS.index("square of the mean")] + averages[:, SUMS.index("variance")]
        kept[f"{start} {says}"] = np.stack([averages[:, SUMS.index("mean")], moment])
        print(f"VISIT {sys.argv[1]} {start}, {says}: {ns:.0f} ns a visit and chain, {ns / measured:.2f} times a measured one; largest absolute effect per allele {np.max(np.abs(chains.states()) * 127.0 / scales):.1f}", flush=True)
np.savez(sys.argv[2], **kept)

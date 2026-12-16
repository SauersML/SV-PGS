"""Gibbs sweeps after the package's own fit, its learned prior held: do they make the score better?

These are the scripts that measured it, as they ran. They are not part of the package and were never on the main branch.

Traits in strong LD whose exact answer is known (benchmarks/shared_people.py), 10% of the records causal, h2 0.2:

    uv run --with msprime python -m benchmarks.sweeps_after_fit.dense_fit 0.1 0.2 9,10,11,13,14,15 OUT 3
"""

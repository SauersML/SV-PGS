"""Gibbs sweeps after the package's own fit, its learned prior held: do they make the score better?

These are the scripts that measured it, as they ran. They are not part of the package and were never on the main branch.

Quantitative traits, and traits with no signal, on a cohort of benchmarks/prior_study:

    uv run python -m benchmarks.sweeps_after_fit.after_fit COHORT 5000 0.05 sparse,annotated 0,1,2,3,4 OUT 4

Yes/no traits:

    uv run python -m benchmarks.sweeps_after_fit.ladder COHORT 10000 0.05 binary_20 0,1,2,3,4 OUT 4 learned

The last number is how many traits are fitted side by side; each gets its share of the processors. ACC_LONG=0 leaves out the long chain from zero.
"""

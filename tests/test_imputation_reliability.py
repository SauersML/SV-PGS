import numpy as np
import pytest

from sv_pgs.imputation_reliability import checked_log_reliability, standardized_terms


def test_a_calibrated_dosage_is_not_shrunk_twice_the_audits_counterexample():
    """q = 0.25, Var(G) = 0.5, tau^2 = 2: a calibrated dosage has Var(D) = q Var(G) = 0.125, and the standardized
    coefficient's prior variance is Var(D) tau^2 = 0.25, not q Var(D) tau^2 = 0.0625. Against a record measured
    exactly with the same Var(G), its offset is lower by log q once, and both have the same log Var(G)."""
    offset, log_genotype_variance = standardized_terms(127.0 * np.sqrt([0.5, 0.125]), np.full(2, 127), np.log([1.0, 0.25]))
    tau_squared = 2.0
    np.testing.assert_allclose(np.exp(offset - offset[0]) * 0.5 * tau_squared, [1.0, 0.25])
    np.testing.assert_allclose(log_genotype_variance, np.log([0.5, 0.5]))


def test_a_posterior_mean_dosage_has_covariance_with_its_genotype_equal_to_its_variance():
    """The identity the offset rests on, Cov(G, E[G | O]) = Var(E[G | O]), by exact enumeration of a genotype read
    through a noisy assay [own-sim: the algebra only]; the reliability is then Var(D) / Var(G)."""
    frequency = 0.3
    genotype_prior = np.array([(1 - frequency) ** 2, 2 * frequency * (1 - frequency), frequency**2])
    # O in {0, ..., 4}: a noisy read count whose law depends on G
    likelihood = np.array([[0.7, 0.2, 0.1, 0.0, 0.0], [0.1, 0.3, 0.3, 0.2, 0.1], [0.0, 0.0, 0.2, 0.3, 0.5]])
    joint = genotype_prior[:, None] * likelihood
    posterior_mean = (np.arange(3)[:, None] * joint).sum(axis=0) / joint.sum(axis=0)
    genotypes = np.arange(3.0)
    mean = genotype_prior @ genotypes
    covariance = sum(joint[g, o] * (g - mean) * (posterior_mean[o] - mean) for g in range(3) for o in range(5))
    dosage_variance = joint.sum(axis=0) @ (posterior_mean - mean) ** 2
    genotype_variance = genotype_prior @ (genotypes - mean) ** 2
    assert covariance == pytest.approx(dosage_variance, rel=1e-12)
    reliability = covariance**2 / (dosage_variance * genotype_variance)
    _offset, log_genotype_variance = standardized_terms(127.0 * np.sqrt([dosage_variance]), np.array([127]), np.log([reliability]))
    assert np.exp(log_genotype_variance[0]) == pytest.approx(genotype_variance, rel=1e-12)


def test_the_encoding_scale_cancels_in_the_raw_unit():
    """A copy-number column with 84 codes per copy and a dosage column with 127 per allele, both of raw-unit variance
    0.4: the same offset, whatever their code spreads."""
    units = np.array([127, 84], dtype=np.uint8)
    offset, _log_genotype_variance = standardized_terms(np.sqrt(0.4) * units, units, np.zeros(2))
    np.testing.assert_allclose(offset, [0.0, 0.0], atol=1e-14)


def test_what_is_not_a_measurement_is_refused():
    with pytest.raises(ValueError, match="log reliability"):
        checked_log_reliability(np.array([0.1, 0.0]), "a source")
    with pytest.raises(ValueError, match="positive training spread"):
        standardized_terms(np.array([1.0, 0.0]), np.full(2, 127), np.zeros(2))

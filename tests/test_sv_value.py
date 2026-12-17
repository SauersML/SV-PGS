"""The formula for an SV's worth against its limits and a direct average."""
import numpy as np

from benchmarks import sv_value


def test_the_learned_share_is_the_average_over_draws():
    rng, causal = np.random.default_rng(4), 0.05
    for signal in (0.5, 5.0, 50.0):
        effect = np.where(rng.random(2_000_000) < causal, rng.normal(size=2_000_000) * np.sqrt(signal), 0.0)
        seen = effect + rng.normal(size=effect.size)
        odds = causal / (1 - causal) / np.sqrt(1 + signal) * np.exp(0.5 * seen**2 * signal / (1 + signal))
        recovered = np.mean(effect * seen * signal / (1 + signal) * odds / (1 + odds)) / np.mean(effect**2)
        np.testing.assert_allclose(sv_value.learned(signal, causal), recovered, atol=0.01)
    np.testing.assert_allclose(sv_value.learned(3.0, 1.0), 0.75, rtol=1e-6)


def test_an_sv_is_worth_what_its_neighbours_do_not_predict():
    np.testing.assert_allclose(sv_value.known(0.4, 1.0), 1.0)
    np.testing.assert_allclose(sv_value.known(0.4, 0.0), 0.4)
    np.testing.assert_allclose(sv_value.gain(0.01, 0.4, 1.0, 1e9, 1.0, 0.01), 0.6 * 0.01, rtol=1e-3)
    # A measurement z* = sqrt(q) z + sqrt(1 - q) e beside a tag x with correlation sqrt(R2): the regression of z on both.
    tagging, quality = 0.7, 0.6
    both = np.array([[1.0, np.sqrt(tagging * quality)], [np.sqrt(tagging * quality), 1.0]])
    with_z = np.sqrt([tagging, quality])
    np.testing.assert_allclose(sv_value.known(tagging, quality), with_z @ np.linalg.solve(both, with_z))

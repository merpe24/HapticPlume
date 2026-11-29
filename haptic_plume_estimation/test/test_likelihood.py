"""
Unit tests for haptic_plume_estimation.likelihood (explainer sections 6.1, 6.2).

:author: premmm
:date: November 25, 2026
"""

from haptic_plume_estimation.likelihood import (
    gaussian_log_likelihood,
    mixed_log_likelihood
)

import numpy as np

R = 0.1             # likelihood deviation [kg/m^3]
P_MISS = 0.4        # chance the drone sits in a gap between puffs
SIGMA_PCT = 0.5     # puff swing as a fraction of g
Z_TH = 0.045        # miss/hit line [kg/m^3]
G = np.array([0.0, 0.05, 0.2, 0.5, 1.0, 100.0])   # B, three new, A, a silly one


def test_miss_never_below_floor():
    """Check a miss never scores below ln(P_m), the gap excuse (section 6.1)."""
    scores = mixed_log_likelihood(0.0, G, R, P_MISS, SIGMA_PCT, Z_TH)
    assert np.all(scores >= np.log(P_MISS))


def test_switched_off_equals_gaussian():
    """Check a hit with P_m = 0 and sigma_pct = 0 matches Eq. (9) (section 6.2)."""
    mixed = mixed_log_likelihood(0.5, G, R, 0.0, 0.0, Z_TH)
    gauss = gaussian_log_likelihood(0.5, G, R)
    np.testing.assert_allclose(mixed, gauss)


def test_one_score_per_particle():
    """Check there is one score per particle, on a miss and on a hit."""
    for z in (0.0, 0.5):
        assert mixed_log_likelihood(z, G, R, P_MISS, SIGMA_PCT, Z_TH).shape == G.shape

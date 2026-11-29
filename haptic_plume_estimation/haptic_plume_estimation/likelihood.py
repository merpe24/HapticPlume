"""
Mixed likelihood for puff gas.

The Gaussian likelihood of particle_filter.py (Eq. 9).
treats every reading as the plume value plus noise.
The mixed likelihood adds a miss probability
P_m: a reading below z_th means "a gap between puffs or the plume is weak here".

Pure numpy, no ROS, no scipy, so a run still replays offline (decision D7).

:author: premmm
:date: November 18, 2026
"""

import math

import numpy as np


def gaussian_log_likelihood(z, g, r):
    """
    Score the current filter uses, Eq. (9): reading z against prediction g.

    Formula: - ln(r√2π) - 1/2((z-g)/r)^2 (see seciton 2.2)

    :param z: compensated measurement [kg/m^3]
    :param g: (N,) concentration each particle predicts here [kg/m^3]
    :param r: likelihood deviation, Eq. (10) [kg/m^3]
    :return: (N,) log-likelihood per particle
    :rtype: numpy.ndarray
    """
    g = np.asarray(g, dtype=float)
    return -0.5 * ((z - g) / r) ** 2 - np.log(r * np.sqrt(2.0 * np.pi))


_erf = np.vectorize(math.erf)


def _norm_cdf(x):
    """
    Return the standard normal CDF Phi(x), from erf (explainer section 4).

    :param x: z-score, a number or an array
    :return: area under the standard bell left of x
    :rtype: numpy.ndarray
    """
    return 0.5 + 0.5 * _erf(x / np.sqrt(2.0))


def mixed_log_likelihood(z, g, r, p_miss, sigma_pct, z_th):
    """
    Mixed (gap of gas) score, look at Hit or Miss note: reading z vs prediction g.

    Formula:
    - sigma = √((g * sigma_pct)^2 + r^2)
    - Miss (in gap) = Pm + (1 - Pm) * Phi(u)
    - Hit (in gas) = (1 - Pm) * (1/sigma√2pi) * e^-(z-g)^2/(2*sigma^2)

    :param z: compensated readings [kg/m^3]
    :param g: (N,) predictions of each particle [kg/m^3]
    :param r: likelihood deviation [kg/m^3]
    :param sigma_pct: swing percentage of g
    :param z_th: miss/hit threshold eg. 0.045 [kg/m^3]
    :return: (N,) log-likelihood per particle
    :rtype: numpy.ndarray
    """
    g = np.asarray(g, dtype=float)
    sigma = np.sqrt(r ** 2 + (sigma_pct * g) ** 2)
    if z < z_th:
        return np.log(p_miss + (1.0 - p_miss) * _norm_cdf((z_th - g) / sigma))
    return (np.log(1.0 - p_miss)
            - 0.5 * ((z - g) / sigma) ** 2
            - np.log(sigma * np.sqrt(2.0 * np.pi)))


if __name__ == '__main__':
    g = np.array([0.0, 0.05, 0.2, 0.5, 1.0])
    for z in (0.0, 0.5):
        gauss = gaussian_log_likelihood(z, g, 0.1)
        mixed = mixed_log_likelihood(z, g, 0.1, 0.4, 0.5, 0.045)
        gauss = gauss - gauss.max()
        mixed = mixed - mixed.max()
        print(f'z = {z}')
        for gi, a, b, in zip(g, gauss, mixed):
            print(f' g = {gi:4.2f} gaussian {a:9.3f} mixed {b:7.3f}')

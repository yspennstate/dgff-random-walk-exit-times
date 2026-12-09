"""Variance of the remainder D in the pinned coupling h = chi - chi(0) + D
(Lemma 3.1 (Pinned field and Dirichlet field); the paper writes Xi for D).

For the zero-boundary DGFF chi^N on B(N) (SRW Green covariance) and a much larger
box B(K), the quantity
    V_{N,K}(x) = Var(chi^K_x - chi^K_0) - Var(chi^N_x - chi^N_0)
is the variance of the harmonic remainder in the Gibbs-Markov decomposition of
chi^K - chi^K(0) on B(N); as K -> infinity it increases to Var D_x = 2a(x) - Var(chi^N_x - chi^N_0).
The script computes V_{N,K}(x) by spectral sums in double precision for x in B(rho N) and
reports its minimum and maximum; Lemma 3.1 asserts 0 <= Var D_x <= C(rho).

Usage: python3 check_pinned_coupling.py [rho] [N1 N2 ...] (K = 16 N)
"""
import sys
from math import pi as PI

import numpy as np


def var_diff(Nbox, xs):
    """Var(chi_x - chi_0) for chi the DGFF on B(Nbox), x = (x1, x2) on the grid xs^2."""
    n = 2 * Nbox + 1
    j = np.arange(1, n + 1)
    th = j * PI / (n + 1)
    mu = 1 - (np.cos(th)[:, None] + np.cos(th)[None, :]) / 2
    W = 1 / mu
    phi = lambda x: np.sqrt(2 / (n + 1)) * np.sin(j * PI * (np.asarray(x)[:, None] + Nbox + 1) / (n + 1))
    Px = phi(xs)                    # rows: x coordinate, cols: mode
    P0 = phi([0])[0]
    A = Px ** 2                     # phi_j(x)^2
    Q = Px * P0[None, :]            # phi_j(x) phi_j(0)
    t1 = A @ W @ A.T                # sum phi_j(x1)^2 phi_k(x2)^2 / mu
    t2 = Q @ W @ Q.T
    t3 = (P0 ** 2) @ W @ (P0 ** 2)
    return t1 - 2 * t2 + t3


def main():
    rho = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    Ns = [int(a) for a in sys.argv[2:]] or [16, 32, 64]
    print(f'rho={rho}, K=16N')
    for N in Ns:
        m = int(rho * N)
        xs = np.arange(-m, m + 1)
        V = var_diff(16 * N, xs) - var_diff(N, xs)
        print(f'N={N:4d}: x in B({m}): min V = {V.min():.6f}, max V = {V.max():.6f}, '
              f'V at x=(m,0): {V[-1, m]:.6f}, at x=(m,m): {V[-1, -1]:.6f}')


if __name__ == '__main__':
    main()

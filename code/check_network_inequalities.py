"""Finite-network checks of the deterministic inequalities used in the paper.

For Dirichlet DGFF samples on B(4R) (re-centred at the origin) and conductances
c_xy = exp(beta (h_x + h_y)) on the network B(R) u Z (Z = external vertex
boundary of B(R)), this script checks, by direct linear algebra in floating point:

 (1) every interior site has a neighbour with strictly larger u, where
     u(x) = E^x exp(-tau/t)   (existence of an increasing path, Lemma 'Laplace transform of the exit time');
 (2) the Caccioppoli inequality
       sum_{edges in B(R/2)} c (du)^2 + t^{-1} sum_{B(R/2)} pi u^2 <= cap(B(R/2), Z)
     (same lemma);
 (3) P^0(tau <= t) <= e u(0) for integer t;
 (4) G_Z(x,y) <= G_Z(y,y) = pi(y) R(y,Z) and max_x E^x tau <= sum_y pi(y) R(y,Z)
     (Lemma 'Green function and return probability');
 (5) the four-strip bound cap(B(R/2),Z) <= sum of the four strip conductances
     (proof of Lemma 'Annular capacity');
 (6) the random-path flow bound R(0,Z) <= m sum_i R_i for the dyadic arm families
     (Lemma 'Gluing path families');
 (7) monotonicity of p_{2k}, the finite-speed bound (T+1) p_{2T} <= pi(0) R(0,Z_{2T})
     and the Cauchy-Schwarz bound P^0(X_T in A)^2 <= p_{2T} pi(A)/pi(0) (Lemma 'Green function and return probability').

Usage: python3 check_network_inequalities.py [R] [fields] [seed]
"""
import sys
from math import e, sqrt, pi as PI

import numpy as np
from scipy.fft import dstn


def dgff_box(K, rng):
    """Zero-boundary DGFF on B(K) with SRW Green covariance (precision Lap/4)."""
    n = 2 * K + 1
    th = np.arange(1, n + 1) * PI / (n + 1)
    mu = 1 - (np.cos(th)[:, None] + np.cos(th)[None, :]) / 2
    z = rng.standard_normal((n, n)) / np.sqrt(mu)
    # orthonormal DST-I: phi_j(x) = sqrt(2/(n+1)) sin(j pi x/(n+1))
    return dstn(z, type=1, norm='ortho')


class Net:
    def __init__(self, field, K, R):
        # field indexed by [x+K, y+K]; network = B(R) u Z, edges with an endpoint in B(R)
        self.R = R
        pts = [(x, y) for x in range(-R - 1, R + 2) for y in range(-R - 1, R + 2)
               if max(abs(x), abs(y)) <= R or (max(abs(x), abs(y)) == R + 1 and min(abs(x), abs(y)) <= R)]
        self.pts = pts
        self.ix = {p: i for i, p in enumerate(pts)}
        self.inner = np.array([max(abs(x), abs(y)) <= R for x, y in pts])
        edges = []
        for (x, y) in pts:
            for (u, v) in ((x + 1, y), (x, y + 1)):
                if (u, v) in self.ix and (max(abs(x), abs(y)) <= R or max(abs(u), abs(v)) <= R):
                    edges.append((self.ix[(x, y)], self.ix[(u, v)]))
        self.a = np.array([p for p, q in edges]); self.b = np.array([q for p, q in edges])
        self.h = np.array([field[x + K, y + K] for x, y in pts])

    def setbeta(self, beta):
        n = len(self.pts)
        self.c = np.exp(beta * (self.h[self.a] + self.h[self.b]))
        L = np.zeros((n, n))
        np.add.at(L, (self.a, self.b), -self.c); np.add.at(L, (self.b, self.a), -self.c)
        np.add.at(L, (self.a, self.a), self.c); np.add.at(L, (self.b, self.b), self.c)
        self.L = L
        self.pi = np.diag(L).copy()   # incident conductance sums (only for B(R) is this pi)

    def potential(self, one, zero):
        n = len(self.pts)
        v = np.zeros(n); v[one] = 1.0
        free = ~(one | zero)
        v[free] = np.linalg.solve(self.L[np.ix_(free, free)], -self.L[np.ix_(free, one)] @ np.ones(one.sum()))
        return v, float(v @ self.L @ v)


def main():
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261209
    rng = np.random.default_rng(seed)
    K = 4 * R
    worst = {}

    def rec(key, val, mode=max):
        worst[key] = val if key not in worst else mode(worst[key], val)

    for sample in range(count):
        f = dgff_box(K, rng)
        f = f - f[K, K]
        net = Net(f, K, R)
        P = np.array(net.pts)
        rad = np.max(np.abs(P), axis=1)
        Zs = ~net.inner
        half = rad <= R // 2
        for beta in (0.3, 0.8, 1.5, 2.5):
            net.setbeta(beta)
            inn = net.inner
            # capacity and equilibrium potential
            eta, cap = net.potential(half, Zs)
            # (5) four strips: right strip x in [R//2, R+1], |y| <= R+1, voltage 1 at x=R//2, 0 at x=R+1
            strips = 0.0
            Kf = f
            for rot in range(4):
                g = np.rot90(Kf, rot)  # rotated field, same lattice
                xs = range(R // 2, R + 2); ys = range(-R - 1, R + 2)
                sp = [(x, y) for x in xs for y in ys]
                si = {p: i for i, p in enumerate(sp)}
                n = len(sp); Ls = np.zeros((n, n))
                for (x, y) in sp:
                    for (u, v) in ((x + 1, y), (x, y + 1)):
                        if (u, v) in si:
                            c = np.exp(beta * (g[x + K, y + K] + g[u + K, v + K]))
                            i, j = si[(x, y)], si[(u, v)]
                            Ls[i, i] += c; Ls[j, j] += c; Ls[i, j] -= c; Ls[j, i] -= c
                one = np.array([x == R // 2 for x, y in sp]); zero = np.array([x == R + 1 for x, y in sp])
                v = np.zeros(n); v[one] = 1; fr = ~(one | zero)
                v[fr] = np.linalg.solve(Ls[np.ix_(fr, fr)], -Ls[np.ix_(fr, one)] @ np.ones(one.sum()))
                strips += float(v @ Ls @ v)
            rec('(5) cap / sum of strip conductances', cap / strips)
            # Green function of the killed walk: G = (L_inner)^{-1} diag(pi) in visit units
            Li = net.L[np.ix_(inn, inn)]
            pii = net.pi[inn]
            Ginv = np.linalg.inv(Li)                  # Green kernel in resistance units: g(x,y)
            G = Ginv * pii[None, :]                   # expected visits to y from x
            diag = np.diag(G)
            rec('(4) max_x,y G(x,y)/G(y,y)', float(np.max(G / diag[None, :])))
            Et = G.sum(axis=1)
            rec('(4) max_x E^x tau / sum_y pi(y)R(y,Z)', float(Et.max() / diag.sum()))
            # (6) flow bound for arm families from 0 (rectangles in the field on B(K))
            R0Z = Ginv[net.ix[(0, 0)] if False else list(np.where(inn)[0]).index(net.ix[(0, 0)]),
                       list(np.where(inn)[0]).index(net.ix[(0, 0)])]
            fam = []
            def rect_res(x0, x1, y0, y1, horizontal):
                sp = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
                si = {p: i for i, p in enumerate(sp)}; n = len(sp); Ls = np.zeros((n, n))
                for (x, y) in sp:
                    for (u, v) in ((x + 1, y), (x, y + 1)):
                        if (u, v) in si:
                            c = np.exp(beta * (f[x + K, y + K] + f[u + K, v + K]))
                            i, j = si[(x, y)], si[(u, v)]
                            Ls[i, i] += c; Ls[j, j] += c; Ls[i, j] -= c; Ls[j, i] -= c
                if horizontal:
                    one = np.array([x == x0 for x, y in sp]); zero = np.array([x == x1 for x, y in sp])
                else:
                    one = np.array([y == y0 for x, y in sp]); zero = np.array([y == y1 for x, y in sp])
                v = np.zeros(n); v[one] = 1; fr = ~(one | zero)
                v[fr] = np.linalg.solve(Ls[np.ix_(fr, fr)], -Ls[np.ix_(fr, one)] @ np.ones(one.sum()))
                return 1.0 / float(v @ Ls @ v)
            for (p, q) in (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 0), (1, -1))):
                fam.append(np.exp(-beta * (f[p[0] + K, p[1] + K] + f[q[0] + K, q[1] + K])))
            s = 1
            while 2 * s <= R:
                fam.append(rect_res(s, 4 * s, -s, s, True))
                fam.append(rect_res(2 * s, 4 * s, -2 * s, 2 * s, False))
                s *= 2
            fam.append(rect_res(s, 3 * R, -s, s, True))   # largest horizontal rectangle, extended
            m = len(fam)
            rec('(6) R(0,Z) / (m sum_i R_i)', R0Z / (m * sum(fam)))
            for t in (5.0, 50.0, 500.0, 5000.0):
                mm = np.expm1(1 / t)
                A = Li + mm * np.diag(pii)
                u = np.ones(len(net.pts))
                u[inn] = np.linalg.solve(A, -net.L[np.ix_(inn, ~inn)] @ np.ones((~inn).sum()))
                # (1) larger neighbour
                nbmax = np.full(len(net.pts), -np.inf)
                np.maximum.at(nbmax, net.a, u[net.b]); np.maximum.at(nbmax, net.b, u[net.a])
                rec('(1) min over B(R) of (max neighbour u - u) [>0]', float(np.min(nbmax[inn] - u[inn])), min)
                # (2) Caccioppoli
                loc = half[net.a] & half[net.b]
                lhs = np.sum(net.c[loc] * (u[net.a[loc]] - u[net.b[loc]]) ** 2) + np.sum(net.pi[half] * u[half] ** 2) / t
                rec('(2) Caccioppoli ratio', lhs / cap)
                # (3) P(tau <= t) <= e u(0)
                Pk = (-Li / pii[:, None]); np.fill_diagonal(Pk, 0)
                dist = np.zeros(inn.sum()); dist[list(np.where(inn)[0]).index(net.ix[(0, 0)])] = 1
                for _ in range(int(t)):
                    dist = dist @ Pk
                    if dist.sum() < 1e-15:
                        break
                rec('(3) P(tau<=t)/(e u(0))', (1 - dist.sum()) / (e * u[net.ix[(0, 0)]]))
        # (7) return probabilities on B(2T), T = R//2
        T = R // 2
        net2 = Net(f, K, 2 * T)
        for beta in (0.3, 0.8, 1.5, 2.5):
            net2.setbeta(beta)
            inn = net2.inner
            Li = net2.L[np.ix_(inn, inn)]; pii = net2.pi[inn]
            idx = list(np.where(inn)[0]); o = idx.index(net2.ix[(0, 0)])
            Ginv = np.linalg.inv(Li)
            bound = pii[o] * Ginv[o, o]
            Pk = (-Li / pii[:, None]); np.fill_diagonal(Pk, 0)
            dist = np.zeros(len(idx)); dist[o] = 1
            ps = [1.0]; dT = None
            for k in range(1, 2 * T + 1):
                dist = dist @ Pk
                ps.append(dist[o])
                if k == T:
                    dT = dist.copy()
            ev = ps[0::2]
            rec('(7) largest increase p_{2k+2}-p_{2k} [<=0]', float(max(np.diff(ev))))
            rec('(7) (T+1)p_{2T}/(pi(0)R(0,Z_{2T}))', (T + 1) * ps[2 * T] / bound)
            Pidx = np.array(net2.pts)[idx]
            radi = np.max(np.abs(Pidx), axis=1)
            for r in range(0, 2 * T + 1):
                A = radi <= r
                rec('(7) Cauchy-Schwarz ratio P(X_T in A)^2 / (p_2T pi(A)/pi(0))',
                    dT[A].sum() ** 2 / (ps[2 * T] * pii[A].sum() / pii[o]))
    print(f'R={R} fields={count} seed={seed} betas=0.3,0.8,1.5,2.5')
    for k, v in worst.items():
        print(f'{k}: {v:.6g}')


if __name__ == '__main__':
    main()

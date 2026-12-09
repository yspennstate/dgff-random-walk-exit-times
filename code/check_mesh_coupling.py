"""Independent discrete Green and interpolation checks for the two-mesh coupling."""
import numpy as np
from scipy import sparse
from scipy.fft import dstn, idstn


def spectrum(r):
    c = np.cos(np.pi * np.arange(1, 2 * r) / (2 * r))
    return 1 - (c[:, None] + c[None, :]) * .5


def green_diagonal(r, xy, eig):
    k = np.pi * np.arange(1, 2 * r) / (2 * r)
    x, y = xy
    a = np.sin(k * (x + r))**2
    b = np.sin(k * (y + r))**2
    return np.einsum('i,ij,j->', a, 1 / eig, b) / r**2


def inverse(eig, rhs):
    return idstn(dstn(rhs, type=1, norm='ortho') / eig, type=1, norm='ortho')


def barycentric(x, y, l):
    i, a = divmod(x, l)
    j, b = divmod(y, l)
    if a >= b:
        return [(i, j, l-a), (i+1, j, a-b), (i+1, j+1, b)]
    return [(i, j, l-b), (i, j+1, b-a), (i+1, j+1, a)]


def precision(r):
    size = 2*r-1
    line = sparse.diags(([-1]*(size-1), [2]*size, [-1]*(size-1)), (-1, 0, 1), dtype='int64')
    return sparse.kronsum(line, line, format='csr')


def check_stiffness(L, l):
    R = L*l
    rows, cols, vals = [], [], []
    for x in range(1-R, R):
        for y in range(1-R, R):
            for i, j, weight in barycentric(x, y, l):
                if weight and abs(i) < L and abs(j) < L:
                    rows.append((x+R-1)*(2*R-1)+y+R-1)
                    cols.append((i+L-1)*(2*L-1)+j+L-1)
                    vals.append(weight)
    T = sparse.csr_matrix((vals, (rows, cols)), shape=((2*R-1)**2, (2*L-1)**2), dtype='int64')
    error = T.T @ precision(R) @ T - l*l * precision(L)
    assert error.nnz == 0


def check_comparison(L, l, pad):
    j = (L//4, -L//8)
    R, r = L*l, pad*l
    coarse_eig, fine_eig, local_eig = spectrum(L), spectrum(R), spectrum(r)
    rhs = np.zeros_like(coarse_eig)
    rhs[L-1+j[0], L-1+j[1]] = 1
    row = np.pad(inverse(coarse_eig, rhs), 1)
    def interp(dx, dy):
        return sum(row[L+i, L+k]*w/l for i, k, w in barycentric(j[0]*l+dx, j[1]*l+dy, l))
    rhs = np.zeros_like(local_eig)
    for k in range(1-r, r):
        rhs[0, k+r-1] += interp(-r, k) / 4
        rhs[-1, k+r-1] += interp(r, k) / 4
        rhs[k+r-1, 0] += interp(k, -r) / 4
        rhs[k+r-1, -1] += interp(k, r) / 4
    cross = inverse(local_eig, rhs)
    coarse_var = row[L+j[0], L+j[1]]
    differences = []
    for x in (-l, 0, l):
        for y in (-l, 0, l):
            large = green_diagonal(R, (j[0]*l+x, j[1]*l+y), fine_eig)
            local = green_diagonal(r, (x, y), local_eig)
            differences.append(large - local + coarse_var - 2*cross[x+r-1, y+r-1])
    assert min(differences) >= -1e-10
    return min(differences), max(differences)


if __name__ == '__main__':
    for L in (3, 6, 12):
        for l in (2, 3, 4, 5):
            check_stiffness(L, l)
    print('# 12 exact integer stiffness identities')
    print('coarse_radius\trefinement\tpad_in_cells\tmin_difference_variance\tmax_difference_variance')
    for L in (8, 16, 32, 64, 128):
        for l in (2, 4):
            for p in (2, 4):
                print(L, l, p, *[f'{a:.8f}' for a in check_comparison(L, l, p)], sep='\t', flush=True)

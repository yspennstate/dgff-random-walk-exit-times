"""Exact primal/dual electrode and killed-occupation comparisons on finite graphs."""
from fractions import Fraction as Q
from itertools import product
from random import Random


def solve(a, b):
    m = [list(row) + [b[i]] for i, row in enumerate(a)]
    for i in range(len(m)):
        pivot = next(j for j in range(i, len(m)) if m[j][i])
        m[i], m[pivot] = m[pivot], m[i]
        div = m[i][i]
        m[i] = [v / div for v in m[i]]
        for j in range(len(m)):
            if i != j and m[j][i]:
                scale = m[j][i]
                m[j] = [u - scale * v for u, v in zip(m[j], m[i])]
    return [row[-1] for row in m]


def laplacian(vertices, edges):
    ix = {v: i for i, v in enumerate(vertices)}
    n = len(vertices)
    a = [[Q(0) for _ in range(n)] for _ in range(n)]
    for u, v, c in edges:
        i, j = ix[u], ix[v]
        a[i][i] += c
        a[j][j] += c
        a[i][j] -= c
        a[j][i] -= c
    return a


def capacity(vertices, edges, lo, hi):
    a = laplacian(vertices, edges)
    vol = [Q(int(v in hi)) for v in vertices]
    free = [i for i, v in enumerate(vertices) if v not in lo | hi]
    b = [-sum(a[i][j] * vol[j] for j in range(len(vol))) for i in free]
    for i, value in zip(free, solve([[a[i][j] for j in free] for i in free], b)):
        vol[i] = value
    return sum(vol[i]*a[i][j]*vol[j] for i in range(len(vol)) for j in range(len(vol)))


def check(m, n, rng):
    cells = list(product(range(m+1),range(n+1)))
    faces = list(product(range(-1,m+1),range(n)))
    primal, dual = [], []
    for x,y in cells:
        if y < n:
            c = Q(rng.randint(1, 7), rng.randint(1, 5))
            primal.append(((x,y),(x,y+1),c))
            dual.append(((x-1,y),(x,y),1/c))
        if x < m:
            c = Q(rng.randint(1, 7), rng.randint(1, 5))
            primal.append(((x,y),(x+1,y),c))
            if 0 < y < n:
                dual.append(((x,y-1),(x,y),1/c))
    v = capacity(cells, primal, {p for p in cells if p[1] == 0},
                 {p for p in cells if p[1] == n})
    h = capacity(faces, dual, {p for p in faces if p[0] == -1},
                 {p for p in faces if p[0] == m})
    assert v*h == 1

    a = laplacian(cells, primal)
    inside = [i for i,p in enumerate(cells) if p[0] < m and p[1] < n]
    killed = [[a[i][j] for j in inside] for i in inside]
    mass = [a[i][i] for i in inside]
    expected = solve(killed, mass)
    trace = Q(0)
    for j in range(len(inside)):
        voltage = solve(killed, [Q(int(i == j)) for i in range(len(inside))])
        assert all(0 <= entry <= voltage[j] for entry in voltage)
        trace += mass[j] * voltage[j]
    assert max(expected) <= trace
    return len(inside)**2


if __name__ == '__main__':
    rng = Random(120312)
    count = pairs = 0
    for m,n in product(range(1,5),range(1,5)):
        for _ in range(4):
            pairs += check(m,n,rng)
            count += 1
    print('exact rectangular reciprocity and trace comparisons:',count)
    print('exact entries obeying off-diagonal <= diagonal:',pairs)

"""Exhaustive finite geometry checks for the square-root window construction."""
from itertools import product


def rect(x0, x1, y0, y1):
    return set(product(range(x0, x1 + 1), range(y0, y1 + 1)))


def neighbors(point, star=False):
    x, y = point
    for dx, dy in product((-1, 0, 1), repeat=2):
        if abs(dx) + abs(dy) == 1 or (star and dx and dy):
            yield x + dx, y + dy


def crossing(domain, horizontal, blocked=(), star=False):
    axis = int(not horizontal)
    low = min(p[axis] for p in domain)
    high = max(p[axis] for p in domain)
    available = domain.difference(blocked)
    seen = {p for p in available if p[axis] == low}
    stack = list(seen)
    while stack:
        p = stack.pop()
        if p[axis] == high:
            return True
        for q in neighbors(p, star):
            if q in available and q not in seen:
                seen.add(q)
                stack.append(q)
    return False


def minimal_crossings(domain, horizontal):
    axis = int(not horizontal)
    low = min(p[axis] for p in domain)
    high = max(p[axis] for p in domain)
    def extend(point, visited):
        if point[axis] == high:
            yield visited
            return
        for q in neighbors(point):
            if q in domain and q not in visited and q[axis] != low:
                yield from extend(q, visited | {q})
    for p in domain:
        if p[axis] == low:
            yield from extend(p, {p})


def intersects_every(first, horizontal, second):
    count = 0
    for path in minimal_crossings(first, horizontal):
        assert not crossing(second, not horizontal, path)
        count += 1
    assert count > 0
    return count


def planar_duality(w, h):
    domain = rect(0, w - 1, 0, h - 1)
    coords = sorted(domain)
    good_cross = 0
    for mask in range(1 << len(coords)):
        good = {p for i, p in enumerate(coords) if mask & (1 << i)}
        bad = domain - good
        lr = crossing(domain, True, bad)
        tb = crossing(domain, False, good, star=True)
        assert lr != tb
        good_cross += int(lr)
    return 1 << len(coords), good_cross


if __name__ == '__main__':
    h_arm = rect(-2, 2, -1, 1)
    for dx in (-1, 0, 1):
        v_arm = rect(dx - 1, dx + 1, -2, 2)
        print('Horizontal/vertical gadgets, shift', dx, 'paths', intersects_every(h_arm, True, v_arm))
    connector = rect(2, 4, -2, 2)
    for horizontal in (rect(1, 4, -1, 1), rect(2, 8, -2, 2), rect(2, 12, -2, 2)):
        print('Dyadic arm connector, paths', intersects_every(connector, False, horizontal))
    for w, h in ((2, 2), (3, 4), (4, 3), (4, 4)):
        count, good = planar_duality(w, h)
        print(f'{w} by {h}: {count} masks, {good} nearest-neighbor horizontal crossings')

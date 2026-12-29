"""The loops of the mass tensor method, compiled by Numba. Single precision where the result depends on it."""
import numpy as np
from numba import njit


@njit(cache=True)
def tensors(x, tets, lam, mu):
    """Mass tensors: (start, count, neighbours, K_jk, inverse K_jj); neighbours in the order of the tetrahedra."""
    n = len(x)
    start, count = np.zeros(n + 1, np.int64), np.zeros(n, np.int64)
    for t in tets:
        for j in t:
            start[j + 1] += 3
    start = np.cumsum(start)
    near, block = np.empty(start[-1], np.int64), np.zeros((start[-1], 3, 3), np.float32)
    own, inverse = np.zeros((n, 3, 3), np.float32), np.empty((n, 3, 3), np.float32)
    m, k = np.empty((4, 3), np.float32), np.empty((3, 3), np.float32)
    for t in tets:
        for j in range(4):  # area vector of the face opposite to corner j, towards j
            a, b, c = x[t[(j + 1) % 4]], x[t[(j + 2) % 4]], x[t[(j + 3) % 4]]
            m[j] = np.cross(b - a, c - a)
            if (m[j] * (x[t[j]] - a)).sum() < 0:
                m[j] = -m[j]
        volume = np.float32(6) * np.abs((m[0] * (x[t[0]] - x[t[1]])).sum())  # 36 times the volume
        for i in range(4):
            for j in range(4):
                both = (m[i] * m[j]).sum()
                for a in range(3):
                    for b in range(3):
                        k[a, b] = lam * m[i, a] * m[j, b] + mu * m[i, b] * m[j, a]
                    k[a, a] += mu * both
                k /= volume
                if i == j:
                    own[t[i]] += k
                    continue
                at, end = start[t[i]], start[t[i]] + count[t[i]]
                while at < end and near[at] != t[j]:
                    at += 1
                if at == end:
                    near[at] = t[j]
                    count[t[i]] += 1
                block[at] += k
    for j in range(n):
        k = own[j]
        for a in range(3):
            for b in range(3):
                c, d, e, f = (b + 1) % 3, (b + 2) % 3, (a + 1) % 3, (a + 2) % 3
                inverse[j, a, b] = k[c, e] * k[d, f] - k[c, f] * k[d, e]
        inverse[j] /= (k[0] * inverse[j, :, 0]).sum()
    return start, count, near, block, inverse


@njit(cache=True)
def _settle(j, start, count, near, block, inverse, u):
    """Set a corner to its place of rest, returns the squared length of the step."""
    f0 = f1 = f2 = np.float32(0)
    for at in range(start[j], start[j] + count[j]):
        k, (x, y, z) = block[at], u[near[at]]
        f0 += k[0, 0] * x + k[0, 1] * y + k[0, 2] * z
        f1 += k[1, 0] * x + k[1, 1] * y + k[1, 2] * z
        f2 += k[2, 0] * x + k[2, 1] * y + k[2, 2] * z
    step = np.float32(0)
    for a in range(3):
        new = -inverse[j, a, 0] * f0 - inverse[j, a, 1] * f1 - inverse[j, a, 2] * f2
        step += (new - u[j, a]) * (new - u[j, a])
        u[j, a] = new
    return step


@njit(cache=True)
def relax(start, count, near, block, inverse, fixed, u, tolerance, sweeps):
    """Changes ``u``, returns (number of sweeps, whether every step became short enough)."""
    n = len(u)
    awake = np.zeros(n, np.bool_)
    for j in range(n):
        if fixed[j]:
            awake[near[start[j]:start[j] + count[j]]] = True
    for sweep in range(sweeps):
        after, changed = np.zeros(n, np.bool_), False
        for j in range(n):
            if awake[j] and not fixed[j] and _settle(j, start, count, near, block, inverse, u) > tolerance:
                changed = after[j] = True
                for at in range(start[j], start[j] + count[j]):
                    after[near[at]] = True
                    if not fixed[near[at]]:
                        _settle(near[at], start, count, near, block, inverse, u)
        awake = after
        if not changed:
            return sweep + 1, True
    return sweeps, False


@njit(cache=True)
def regions(x, start, near, anchors, reach):
    """For every vertex the anchors that move it: (start, anchors). Reached over edges that stay within reach."""
    seen, queue = np.full(len(x), -1), np.empty(len(x), np.int64)
    first, out = np.zeros(len(x) + 1, np.int64), np.empty(0, np.int64)
    for fill in (False, True):
        seen[:] = -1
        for i, a in enumerate(anchors):
            queue[0], seen[a], head, tail = a, i, 0, 1
            while head < tail:
                j = queue[head]
                head += 1
                if fill:
                    out[first[j]] = i
                    first[j] += 1
                else:
                    first[j + 1] += 1
                for k in near[start[j]:start[j + 1]]:
                    if seen[k] != i and ((x[k] - x[a]) ** 2).sum() <= reach**2:
                        seen[k] = i
                        queue[tail] = k
                        tail += 1
        if not fill:
            first = np.cumsum(first)
            out = np.empty(first[-1], np.int64)
    first[1:] = first[:-1].copy()
    first[0] = 0
    return first, out


@njit(cache=True)
def warp(points, vertex, start, anchors, places, moved, reach):
    """Weighted mean of the movement of all anchors that belong to the vertex next to each point."""
    out = np.zeros_like(points)
    for i in range(len(points)):
        total = 0.0
        for a in anchors[start[vertex[i]]:start[vertex[i] + 1]]:
            w = max(1 - np.sqrt(((points[i] - places[a]) ** 2).sum()) / reach, 0) ** 2
            total += w
            out[i] += w * moved[a]
        if total > 0:
            out[i] /= total
    return out

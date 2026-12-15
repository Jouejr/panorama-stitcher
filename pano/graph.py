"""N-image registration: which photos overlap, in what order, and where each goes.

1. Match every pair of images and fit a homography with RANSAC.
2. Keep a pair only if it has enough inliers to be a real overlap
   (Brown & Lowe test: inliers > 8 + 0.3 x matches).
3. Build a graph whose edge weights are inlier counts and take its
   maximum spanning tree: the strongest set of links that connects every
   photo without loops. This recovers the order automatically, even when
   the files are shuffled.
4. The reference image is the tree's centre (fewest hops to every other
   image), which keeps the accumulated distortion small. Each image's
   homography to the reference is the product along its tree path.
"""
from collections import deque
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .features import match
from .geometry import ransac_homography, reproj_error


@dataclass
class Edge:
    i: int
    j: int
    H: np.ndarray          # maps points of image i into image j
    n_matches: int
    n_inliers: int
    rmse: float


@dataclass
class Registration:
    to_ref: dict           # image index -> 3x3 homography into the reference frame
    ref: int
    edges: list            # accepted pairwise edges
    tree: list             # (i, j) pairs of the spanning tree
    dropped: list = field(default_factory=list)   # images with no reliable overlap


def pairwise(feats, pts_override=None, ratio=0.75, thresh=4.0):
    """All pairs. pts_override lets the caller re-use matches with transformed coordinates."""
    edges, cache = [], {}
    for i, j in combinations(range(len(feats)), 2):
        a, b = match(feats[i], feats[j], ratio)
        cache[(i, j)] = (a, b)
        if len(a) < 12:
            continue
        e = fit_edge(i, j, a, b, thresh)
        if e:
            edges.append(e)
    return edges, cache


def fit_edge(i, j, a, b, thresh=4.0):
    H, inl = ransac_homography(a, b, thresh=thresh)
    if H is None:
        return None
    n_in = int(inl.sum())
    if n_in < 15 or n_in < 8 + 0.3 * len(a):
        return None
    rmse = float(np.sqrt(np.mean(reproj_error(H, a[inl], b[inl]) ** 2)))
    return Edge(i, j, H, len(a), n_in, rmse)


def max_spanning_tree(n, edges):
    """Prim's algorithm on inlier counts. Returns tree edges and the connected component of node 0's best seed."""
    if not edges:
        return [], {0}
    adj = {k: [] for k in range(n)}
    for e in edges:
        adj[e.i].append((e.n_inliers, e.j, e))
        adj[e.j].append((e.n_inliers, e.i, e))
    seed = max(range(n), key=lambda k: sum(w for w, _, _ in adj[k]))
    seen, tree = {seed}, []
    while True:
        best = None
        for u in seen:
            for w, v, e in adj[u]:
                if v not in seen and (best is None or w > best[0]):
                    best = (w, u, v, e)
        if best is None:
            break
        _, u, v, e = best
        tree.append((u, v, e))
        seen.add(v)
    return tree, seen


def register(n, edges):
    tree, comp = max_spanning_tree(n, edges)
    nbrs = {k: [] for k in comp}
    for u, v, e in tree:
        # H_uv maps u -> v
        H_uv = e.H if (e.i, e.j) == (u, v) else np.linalg.inv(e.H)
        nbrs[u].append((v, H_uv))
        nbrs[v].append((u, np.linalg.inv(H_uv)))

    def hops_from(s):
        d, q = {s: 0}, deque([s])
        while q:
            u = q.popleft()
            for v, _ in nbrs[u]:
                if v not in d:
                    d[v] = d[u] + 1
                    q.append(v)
        return d

    ref = min(comp, key=lambda s: (max(hops_from(s).values()), s))
    # breadth-first from the reference: H_to_ref[v] = H_to_ref[u] @ H_vu
    to_ref, q = {ref: np.eye(3)}, deque([ref])
    while q:
        u = q.popleft()
        for v, H_uv in nbrs[u]:
            if v not in to_ref:
                H_vu = np.linalg.inv(H_uv)          # maps v -> u
                to_ref[v] = to_ref[u] @ H_vu
                to_ref[v] /= to_ref[v][2, 2]
                q.append(v)
    return Registration(to_ref, ref, edges, [(u, v) for u, v, _ in tree],
                        sorted(set(range(n)) - comp))


def order_left_to_right(reg, sizes):
    """Order the registered images by where their centres land in the reference frame."""
    from .geometry import apply_h
    xs = {}
    for k, H in reg.to_ref.items():
        h, w = sizes[k]
        xs[k] = float(apply_h(H, [[w / 2, h / 2]])[0, 0])
    return sorted(xs, key=xs.get)

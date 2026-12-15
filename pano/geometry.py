"""Homography estimation: normalized DLT + RANSAC, written out (Lecture 6).

A homography H (3x3, 8 DoF) maps one view of a plane - or any scene seen
from a camera that only ROTATES - onto another: p' ~ H p.
"""
import numpy as np


def to_h(pts):
    return np.column_stack([pts, np.ones(len(pts))])


def apply_h(H, pts):
    """Map Nx2 points through H, dividing by w."""
    p = to_h(np.asarray(pts, float).reshape(-1, 2)) @ H.T
    w = np.where(np.abs(p[:, 2:3]) < 1e-12, 1e-12, p[:, 2:3])
    return p[:, :2] / w


def _normalize(pts):
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / d if d > 0 else 1.0
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return (to_h(pts) @ T.T)[:, :2], T


def dlt(src, dst):
    """Normalized DLT: each pair gives 2 rows of A h = 0; h = last right singular vector."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    s, Ts = _normalize(src)
    d, Td = _normalize(dst)
    A = np.zeros((2 * len(s), 9))
    x, y, u, v = s[:, 0], s[:, 1], d[:, 0], d[:, 1]
    A[0::2, 0:3] = np.column_stack([-x, -y, -np.ones_like(x)])
    A[0::2, 6:9] = np.column_stack([u * x, u * y, u])
    A[1::2, 3:6] = np.column_stack([-x, -y, -np.ones_like(x)])
    A[1::2, 6:9] = np.column_stack([v * x, v * y, v])
    H = np.linalg.svd(A)[2][-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2]


def _cross2(u, v):
    return u[0] * v[1] - u[1] * v[0]


def reproj_error(H, src, dst):
    """Symmetric transfer error is overkill here; forward error in pixels is enough."""
    return np.linalg.norm(apply_h(H, src) - dst, axis=1)


def ransac_homography(src, dst, thresh=4.0, conf=0.999, max_iters=5000, rng=None):
    """RANSAC (Lecture 6): sample 4 matches, fit H, count inliers, keep the best.

    The number of iterations adapts to the inlier ratio w found so far:
    N = log(1 - conf) / log(1 - w^4). Finally H is refit on all inliers.
    Returns (H, inlier mask) or (None, None).
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    n = len(src)
    if n < 4:
        return None, None
    rng = rng or np.random.default_rng(0)
    best, best_count, N, i = None, 0, max_iters, 0
    while i < N:
        i += 1
        idx = rng.choice(n, 4, replace=False)
        # skip degenerate samples (3 collinear points)
        p = src[idx]
        if min(abs(_cross2(p[b] - p[a], p[c] - p[a]))
               for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))) < 1e-3:
            continue
        try:
            H = dlt(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        inl = reproj_error(H, src, dst) < thresh
        c = int(inl.sum())
        if c > best_count:
            best, best_count = inl, c
            w = c / n
            N = min(max_iters, int(np.ceil(np.log(1 - conf) / np.log(max(1e-12, 1 - w ** 4)))) + 1)
    if best is None or best_count < 4:
        return None, None
    H = dlt(src[best], dst[best])
    inl = reproj_error(H, src, dst) < thresh  # one refinement round
    if inl.sum() >= 4:
        H = dlt(src[inl], dst[inl])
    return H, inl


def focal_from_homography(H):
    """Focal length (px) from a rotation-only homography, image centre at origin.
    Same algebra as OpenCV's focalsFromHomography (Szeliski & Shum). Returns None on failure."""
    h = H.ravel() / H[2, 2]

    def solve(d1, d2, v1, v2):
        if v1 < v2:
            v1, v2, d1, d2 = v2, v1, d2, d1
        if v1 > 0 and v2 > 0:
            return np.sqrt(v1 if abs(d1) > abs(d2) else v2)
        if v1 > 0:
            return np.sqrt(v1)
        return None

    d1, d2 = h[6] * h[7], (h[7] - h[6]) * (h[7] + h[6])
    if abs(d1) < 1e-12 or abs(d2) < 1e-12:
        return None
    f1 = solve(d1, d2, -(h[0] * h[1] + h[3] * h[4]) / d1,
               (h[0] ** 2 + h[3] ** 2 - h[1] ** 2 - h[4] ** 2) / d2)
    d1, d2 = h[0] * h[3] + h[1] * h[4], h[0] ** 2 + h[1] ** 2 - h[3] ** 2 - h[4] ** 2
    if abs(d1) < 1e-12 or abs(d2) < 1e-12:
        return None
    f0 = solve(d1, d2, -h[2] * h[5] / d1, (h[5] ** 2 - h[2] ** 2) / d2)
    if f0 is None or f1 is None:
        return None
    return float(np.sqrt(f0 * f1))

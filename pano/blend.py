"""Exposure compensation and blending.

- Gain compensation (Brown & Lowe 2007): one brightness gain per photo so
  that overlapping regions agree, found by linear least squares.
- Feather blending: each photo's weight falls off towards its border
  (distance transform), so seams fade instead of cutting.
- Multi-band blending (Burt & Adelson): split every photo into Laplacian
  pyramid bands; blend low frequencies over a wide area and high
  frequencies over a narrow one. Colour changes vanish, edges stay sharp.
"""
import cv2
import numpy as np


def gains(patches, masks, offsets, sigma_n=10.0, sigma_g=0.1):
    """Solve for per-image gains g_i minimising
    sum_ij N_ij [ (g_i I_ij - g_j I_ji)^2 / sigma_n^2 + (1 - g_i)^2 / sigma_g^2 ]."""
    n = len(patches)
    A, b = np.zeros((n, n)), np.zeros(n)
    gray = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float64) for p in patches]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ov = _overlap(masks[i], offsets[i], masks[j], offsets[j])
            if ov is None:
                continue
            (si, sj) = ov
            m = (masks[i][si] > 0) & (masks[j][sj] > 0)
            N = m.sum()
            if N < 100:
                continue
            Iij, Iji = gray[i][si][m].mean(), gray[j][sj][m].mean()
            A[i, i] += N * (Iij ** 2 / sigma_n ** 2 + 1 / sigma_g ** 2)
            A[i, j] -= N * Iij * Iji / sigma_n ** 2
            b[i] += N / sigma_g ** 2
    for i in range(n):
        if A[i, i] == 0:
            A[i, i], b[i] = 1.0, 1.0
    return np.linalg.solve(A, b)


def _overlap(m1, o1, m2, o2):
    """Slices into m1 and m2 for the canvas rectangle they share, or None."""
    x0, y0 = max(o1[0], o2[0]), max(o1[1], o2[1])
    x1 = min(o1[0] + m1.shape[1], o2[0] + m2.shape[1])
    y1 = min(o1[1] + m1.shape[0], o2[1] + m2.shape[0])
    if x1 <= x0 or y1 <= y0:
        return None
    return ((slice(y0 - o1[1], y1 - o1[1]), slice(x0 - o1[0], x1 - o1[0])),
            (slice(y0 - o2[1], y1 - o2[1]), slice(x0 - o2[0], x1 - o2[0])))


def _place(canvas_shape, arr, off):
    out = np.zeros(canvas_shape[:2] + arr.shape[2:], arr.dtype)
    out[off[1]:off[1] + arr.shape[0], off[0]:off[0] + arr.shape[1]] = arr
    return out


def feather(patches, masks, offsets, canvas_hw):
    H, W = canvas_hw
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W), np.float32)
    for p, m, o in zip(patches, masks, offsets):
        w = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
        sl = (slice(o[1], o[1] + m.shape[0]), slice(o[0], o[0] + m.shape[1]))
        acc[sl] += p.astype(np.float32) * w[..., None]
        wsum[sl] += w
    out = acc / np.maximum(wsum, 1e-6)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), (wsum > 0).astype(np.uint8) * 255


def seam_masks(masks, offsets, canvas_hw):
    """Each canvas pixel goes to the photo whose border is farthest away (Voronoi-like seams)."""
    H, W = canvas_hw
    best = np.full((H, W), -1.0, np.float32)
    owner = np.full((H, W), -1, np.int32)
    for k, (m, o) in enumerate(zip(masks, offsets)):
        d = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
        d[m == 0] = -1
        sl = (slice(o[1], o[1] + m.shape[0]), slice(o[0], o[0] + m.shape[1]))
        win = d > best[sl]
        best[sl][win] = d[win]
        owner[sl][win] = k
    return owner


def multiband(patches, masks, offsets, canvas_hw, levels=5):
    H, W = canvas_hw
    owner = seam_masks(masks, offsets, canvas_hw)
    pad = 2 ** levels
    Hp, Wp = (H + pad - 1) // pad * pad, (W + pad - 1) // pad * pad
    acc = None
    wacc = None
    for k, (p, m, o) in enumerate(zip(patches, masks, offsets)):
        img = np.zeros((Hp, Wp, 3), np.float32)
        img[:H, :W] = _place((H, W, 3), p, o).astype(np.float32)
        wgt = np.zeros((Hp, Wp), np.float32)
        wgt[:H, :W] = (owner == k).astype(np.float32)
        valid = np.zeros((Hp, Wp), np.float32)
        valid[:H, :W] = _place((H, W), m, o) > 0
        # fill outside the photo with blurred nearby colour so its border doesn't leak dark bands
        img = _fill_outside(img, valid)
        gp_w = [wgt]
        for _ in range(levels):
            gp_w.append(cv2.pyrDown(gp_w[-1]))
        gp = [img]
        for _ in range(levels):
            gp.append(cv2.pyrDown(gp[-1]))
        lp = [gp[i] - cv2.pyrUp(gp[i + 1], dstsize=gp[i].shape[1::-1]) for i in range(levels)] + [gp[-1]]
        if acc is None:
            acc = [np.zeros_like(l) for l in lp]
            wacc = [np.zeros(l.shape[:2], np.float32) for l in lp]
        for i in range(levels + 1):
            acc[i] += lp[i] * gp_w[i][..., None]
            wacc[i] += gp_w[i]
    bands = [a / np.maximum(w, 1e-6)[..., None] for a, w in zip(acc, wacc)]
    out = bands[-1]
    for i in range(levels - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=bands[i].shape[1::-1]) + bands[i]
    out = np.clip(out[:H, :W], 0, 255).astype(np.uint8)
    cover = (owner >= 0).astype(np.uint8) * 255
    out[cover == 0] = 0
    return out, cover


def _fill_outside(img, valid):
    """Push colours outward a few times (normalized blur) so pyramids see no hard black edge."""
    v = valid[..., None]
    filled = img * v
    acc, wsum = filled.copy(), valid.copy()
    small_i, small_w = acc, wsum
    for _ in range(4):
        small_i = cv2.pyrDown(small_i)
        small_w = cv2.pyrDown(small_w)
    big_i, big_w = small_i, small_w
    for _ in range(4):
        big_i = cv2.pyrUp(big_i)
        big_w = cv2.pyrUp(big_w)
    big_i = cv2.resize(big_i, img.shape[1::-1])
    big_w = cv2.resize(big_w, img.shape[1::-1])
    smooth = big_i / np.maximum(big_w, 1e-6)[..., None]
    return np.where(v > 0, img, smooth).astype(np.float32)


def overwrite(patches, masks, offsets, canvas_hw):
    H, W = canvas_hw
    out = np.zeros((H, W, 3), np.uint8)
    cover = np.zeros((H, W), np.uint8)
    for p, m, o in zip(patches, masks, offsets):
        sl = (slice(o[1], o[1] + m.shape[0]), slice(o[0], o[0] + m.shape[1]))
        out[sl][m > 0] = p[m > 0]
        cover[sl] |= m
    return out, cover

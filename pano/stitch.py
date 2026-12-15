"""The full stitcher: N photos in any order -> one panorama."""
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import blend as B
from .features import detect
from .geometry import focal_from_homography
from .graph import fit_edge, order_left_to_right, pairwise, register
from .warp import cylindrical, cylindrical_points, inverse_warp, warped_bounds


@dataclass
class Options:
    features: str = "sift"          # sift | orb
    ratio: float = 0.75             # Lowe's ratio test
    ransac_px: float = 4.0          # RANSAC inlier threshold (compose-scale px)
    blend: str = "multiband"        # multiband | feather | none
    projection: str = "auto"        # auto | plane | cylinder
    gain: bool = True               # exposure compensation
    compose_max: int = 1400         # long side of each photo in the output (px)
    work_max: int = 900             # long side used for feature detection (px)
    max_canvas: int = 12000         # refuse absurd canvases (bad registration)
    crop: bool = True               # crop to the covered area


@dataclass
class Result:
    panorama: np.ndarray
    order: list
    ref: int
    projection: str
    focal: float | None
    edges: list
    dropped: list
    to_ref: dict
    canvas_T: np.ndarray            # reference frame -> canvas (before cropping)
    crop_xy: tuple                  # top-left of the crop inside the canvas
    timings: dict = field(default_factory=dict)


def _resize_long(img, m):
    s = min(1.0, m / max(img.shape[:2]))
    return (cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img), s


def estimate_focal(edges, sizes):
    """Median focal over all accepted pairs, each homography moved to centred coordinates."""
    fs = []
    for e in edges:
        hi, wi = sizes[e.i]
        hj, wj = sizes[e.j]
        Ci = np.array([[1, 0, wi / 2], [0, 1, hi / 2], [0, 0, 1.0]])
        Cj = np.array([[1, 0, wj / 2], [0, 1, hj / 2], [0, 0, 1.0]])
        f = focal_from_homography(np.linalg.inv(Cj) @ e.H @ Ci)
        if f and 0.3 * wi < f < 10 * wi:
            fs.append(f)
    return float(np.median(fs)) if fs else None


def stitch(images, opt: Options | None = None) -> Result:
    opt = opt or Options()
    t = {}
    t0 = time.time()
    comp = [_resize_long(im, opt.compose_max)[0] for im in images]
    feats = []
    for im in comp:
        small, s = _resize_long(im, opt.work_max)
        f = detect(small, opt.features)
        f.pts = f.pts / s                       # keypoints in compose-scale pixels
        feats.append(f)
    t["features"] = time.time() - t0

    t0 = time.time()
    sizes = [im.shape[:2] for im in comp]
    edges, cache = pairwise(feats, ratio=opt.ratio, thresh=opt.ransac_px)
    t["matching+ransac"] = time.time() - t0

    # Planar first. Wide rotations stretch a plane without bound, so in 'auto'
    # we switch to a cylinder when the planar canvas gets much larger than the photos.
    focal = estimate_focal(edges, sizes)
    projection = opt.projection
    if projection == "auto":
        projection = "plane"
        if focal is not None and len(comp) >= 3:
            reg = register(len(comp), edges)
            area = _canvas_area(reg, sizes)
            photos = sum(h * w for h, w in sizes)
            if area > 1.6 * photos or area > opt.max_canvas ** 2 / 4:
                projection = "cylinder"

    masks_src = [np.full(s, 255, np.uint8) for s in sizes]
    if projection == "cylinder":
        if focal is None:
            focal = max(sizes[0])                # ~53 deg field of view
        cyl = [cylindrical(im, focal) for im in comp]
        comp = [c[0] for c in cyl]
        masks_src = [c[1] for c in cyl]
        old_sizes = sizes
        sizes = [im.shape[:2] for im in comp]
        edges = []
        for (i, j), (a, b) in cache.items():
            if len(a) < 12:
                continue
            e = fit_edge(i, j, cylindrical_points(a, old_sizes[i], focal),
                         cylindrical_points(b, old_sizes[j], focal), opt.ransac_px)
            if e:
                edges.append(e)

    reg = register(len(comp), edges)
    order = order_left_to_right(reg, sizes)

    t0 = time.time()
    # canvas: union of all warped photo bounds, shifted so it starts at (0, 0)
    lo, hi = np.array([np.inf, np.inf]), -np.array([np.inf, np.inf])
    for k, H in reg.to_ref.items():
        a, b = warped_bounds(H, sizes[k])
        lo, hi = np.minimum(lo, a), np.maximum(hi, b)
    W, Hh = int(np.ceil(hi[0] - lo[0])), int(np.ceil(hi[1] - lo[1]))
    if max(W, Hh) > opt.max_canvas:
        raise RuntimeError(f"canvas {W}x{Hh} is too large: registration probably failed "
                           f"(try --projection cylinder or more overlap)")
    T = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.0]])
    patches, masks, offsets, idx = [], [], [], []
    for k in order:
        Hc = T @ reg.to_ref[k]
        a, b = warped_bounds(Hc, sizes[k])
        x0, y0 = max(0, int(np.floor(a[0]))), max(0, int(np.floor(a[1])))
        x1, y1 = min(W, int(np.ceil(b[0]))), min(Hh, int(np.ceil(b[1])))
        p, m = inverse_warp(comp[k], Hc, x0, y0, x1 - x0, y1 - y0)
        mm, _ = inverse_warp(masks_src[k], Hc, x0, y0, x1 - x0, y1 - y0)
        m = np.where(mm > 127, m, 0).astype(np.uint8)
        m = cv2.erode(m, np.ones((3, 3), np.uint8))        # drop half-sampled border pixels
        patches.append(p)
        masks.append(m)
        offsets.append((x0, y0))
        idx.append(k)
    t["warp"] = time.time() - t0

    t0 = time.time()
    if opt.gain and len(patches) > 1:
        g = B.gains(patches, masks, offsets)
        patches = [np.clip(p.astype(np.float32) * gi, 0, 255).astype(np.uint8) for p, gi in zip(patches, g)]
    if opt.blend == "multiband" and len(patches) > 1:
        pano, cover = B.multiband(patches, masks, offsets, (Hh, W))
    elif opt.blend == "feather":
        pano, cover = B.feather(patches, masks, offsets, (Hh, W))
    else:
        pano, cover = B.overwrite(patches, masks, offsets, (Hh, W))
    t["blend"] = time.time() - t0

    crop_xy = (0, 0)
    if opt.crop:
        ys, xs = np.nonzero(cover)
        if len(xs):
            pano = pano[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            crop_xy = (int(xs.min()), int(ys.min()))
    return Result(pano, order, reg.ref, projection, focal, reg.edges, reg.dropped, reg.to_ref,
                  T, crop_xy, t)


def _canvas_area(reg, sizes):
    lo, hi = np.array([np.inf, np.inf]), -np.array([np.inf, np.inf])
    for k, H in reg.to_ref.items():
        a, b = warped_bounds(H, sizes[k])
        lo, hi = np.minimum(lo, a), np.maximum(hi, b)
    return float(np.prod(hi - lo))

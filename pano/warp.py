"""Inverse warping and cylindrical projection.

Inverse warping (Lecture 6): for every OUTPUT pixel, ask where it comes from
in the input (apply H^-1) and sample there with bilinear interpolation. Every
output pixel gets exactly one value, so there are no holes - unlike forward
warping, which scatters input pixels and leaves gaps.
"""
import cv2
import numpy as np

from .geometry import apply_h


def warped_bounds(H, size):
    h, w = size
    c = apply_h(H, [[0, 0], [w, 0], [w, h], [0, h]])
    return c.min(axis=0), c.max(axis=0)


def inverse_warp(img, H, x0, y0, out_w, out_h):
    """Render img into the canvas window [x0, x0+out_w) x [y0, y0+out_h).

    For each output pixel p, its source is H^-1 p; cv2.remap does the
    bilinear sampling. Returns (patch, mask).
    """
    Hi = np.linalg.inv(H)
    xs, ys = np.meshgrid(np.arange(x0, x0 + out_w, dtype=np.float32),
                         np.arange(y0, y0 + out_h, dtype=np.float32))
    X = Hi[0, 0] * xs + Hi[0, 1] * ys + Hi[0, 2]
    Y = Hi[1, 0] * xs + Hi[1, 1] * ys + Hi[1, 2]
    W = Hi[2, 0] * xs + Hi[2, 1] * ys + Hi[2, 2]
    W = np.where(np.abs(W) < 1e-9, 1e-9, W)
    mx, my = (X / W).astype(np.float32), (Y / W).astype(np.float32)
    patch = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    h, w = img.shape[:2]
    mask = ((mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1) & (W > 0)).astype(np.uint8) * 255
    return patch, mask


def cylindrical(img, f):
    """Project an image onto a cylinder of radius f (px) around the camera.

    After this, rotating the camera left/right becomes a plain horizontal
    shift, so wide panoramas no longer stretch towards the edges.
    Returns (warped image, valid mask).
    """
    h, w = img.shape[:2]
    cx, cy = w / 2, h / 2
    half = f * np.arctan(cx / f)
    out_w = int(np.ceil(2 * half))
    xs, ys = np.meshgrid(np.arange(out_w, dtype=np.float32), np.arange(h, dtype=np.float32))
    theta = (xs - out_w / 2) / f
    hh = (ys - cy) / f
    X = np.tan(theta)
    mx = (f * X + cx).astype(np.float32)
    my = (f * hh * np.sqrt(X * X + 1) + cy).astype(np.float32)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = ((mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)).astype(np.uint8) * 255
    return out, mask


def cylindrical_points(pts, size, f):
    """Forward-map keypoints onto the same cylinder, so matches need not be recomputed."""
    h, w = size
    cx, cy = w / 2, h / 2
    out_w = int(np.ceil(2 * f * np.arctan(cx / f)))
    x, y = pts[:, 0] - cx, pts[:, 1] - cy
    theta = np.arctan(x / f)
    return np.column_stack([f * theta + out_w / 2, f * y / np.sqrt(x * x + f * f) + cy])

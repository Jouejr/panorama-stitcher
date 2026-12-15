"""Synthetic photo series with KNOWN camera rotations (ground truth).

A wide scene image is treated as what a reference camera sees. Each
"photo" is taken by the same camera centre, turned by a yaw angle (plus a
little pitch and roll, like a hand-held phone), so photo i relates to photo
j by the exact homography  H_ij = K R_j^T R_i K^-1  (Lecture 6: a rotating
camera gives a homography). Photos also get different exposure, vignetting
and noise, so blending has real work to do. Files are saved in SHUFFLED
order: the stitcher has to work the order out itself.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

VIEW_W, VIEW_H, VIEW_F = 640, 480, 1400.0   # each photo: ~26 deg wide
SCENE_F = 1600.0                            # focal of the scene image


def rot(yaw, pitch, roll):
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def K(f, w, h):
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def render_view(scene, R):
    """Photo seen by a camera turned by R. Each view pixel's ray is followed back into the scene."""
    Hs, Ws = scene.shape[:2]
    M = K(SCENE_F, Ws, Hs) @ R @ np.linalg.inv(K(VIEW_F, VIEW_W, VIEW_H))
    xs, ys = np.meshgrid(np.arange(VIEW_W, dtype=np.float64), np.arange(VIEW_H, dtype=np.float64))
    P = np.stack([xs, ys, np.ones_like(xs)], -1) @ M.T
    mx = (P[..., 0] / P[..., 2]).astype(np.float32)
    my = (P[..., 1] / P[..., 2]).astype(np.float32)
    return cv2.remap(scene, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def make_set(scene, n=5, overlap=0.4, seed=0):
    rng = np.random.default_rng(seed)
    fov = 2 * np.arctan(VIEW_W / 2 / VIEW_F)
    step = fov * (1 - overlap)
    yaws = (np.arange(n) - (n - 1) / 2) * step
    rots = [rot(y, rng.normal(0, 0.02), rng.normal(0, 0.02)) for y in yaws]
    photos = []
    yy, xx = np.mgrid[0:VIEW_H, 0:VIEW_W]
    vign = 1 - 0.25 * (((xx - VIEW_W / 2) / (VIEW_W / 2)) ** 2 + ((yy - VIEW_H / 2) / (VIEW_H / 2)) ** 2) / 2
    for R in rots:
        v = render_view(scene, R).astype(np.float32)
        gain = rng.uniform(0.8, 1.2)
        v = v * gain * vign[..., None] + rng.normal(0, 2.0, v.shape)
        photos.append(np.clip(v, 0, 255).astype(np.uint8))
    perm = rng.permutation(n)                      # shuffled file order
    Kv = K(VIEW_F, VIEW_W, VIEW_H)
    gt_H = {}                                      # H mapping photo a -> photo b (file indices)
    for a in range(n):
        for b in range(n):
            Ra, Rb = rots[perm[a]], rots[perm[b]]
            H = Kv @ Rb.T @ Ra @ np.linalg.inv(Kv)
            gt_H[f"{a},{b}"] = (H / H[2, 2]).tolist()
    true_order = [int(np.where(perm == k)[0][0]) for k in range(n)]   # file indices, left -> right
    files = [photos[perm[a]] for a in range(n)]
    return files, {"gt_H": gt_H, "true_order": true_order,
                   "scene_M": {str(a): (K(SCENE_F, scene.shape[1], scene.shape[0]) @ rots[perm[a]]
                                        @ np.linalg.inv(Kv)).tolist() for a in range(n)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", help="a wide, detailed photo to use as the world")
    ap.add_argument("-o", "--outdir", default="synthetic")
    ap.add_argument("-n", "--sets", type=int, default=10)
    ap.add_argument("--photos", type=int, default=5)
    ap.add_argument("--overlap", type=float, default=0.4)
    a = ap.parse_args()
    scene = cv2.imread(a.scene)
    for s in range(a.sets):
        d = Path(a.outdir) / f"set{s:02d}"
        d.mkdir(parents=True, exist_ok=True)
        files, gt = make_set(scene, a.photos, a.overlap, seed=s)
        for k, im in enumerate(files):
            cv2.imwrite(str(d / f"photo{k}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (d / "ground_truth.json").write_text(json.dumps(gt))
    print(f"wrote {a.sets} sets of {a.photos} shuffled photos to {a.outdir}/")


if __name__ == "__main__":
    main()

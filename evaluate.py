"""Measure the stitcher.

Synthetic sets (make_sets.py, ground truth known):
  - alignment error: mean distance (px) between where each photo's corners
    land with the estimated vs the true homography to the reference photo
  - order: was the left-to-right order recovered from shuffled files?
  - mosaic PSNR (dB) against the true scene, for each blending mode

Real sets (any folder of photos named so that sorted order = true order):
  - pairwise inliers and RANSAC RMSE, order recovered from shuffled input, run time
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from pano.geometry import apply_h
from pano.stitch import Options, stitch

IMG_EXT = {".jpg", ".jpeg", ".png"}


def load(folder):
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)
    return files, [cv2.imread(str(p)) for p in files]


def corner_error(est, gt, size):
    h, w = size
    c = [[0, 0], [w, 0], [w, h], [0, h]]
    return float(np.linalg.norm(apply_h(est, c) - apply_h(gt, c), axis=1).mean())


def mosaic_psnr(res, scene, gt):
    """Render the TRUE mosaic in the stitcher's canvas and compare where both have content."""
    pano = res.panorama
    h, w = pano.shape[:2]
    M = np.array(gt["scene_M"][str(res.ref)]) @ np.linalg.inv(res.canvas_T)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64) + res.crop_xy[0],
                         np.arange(h, dtype=np.float64) + res.crop_xy[1])
    P = np.stack([xs, ys, np.ones_like(xs)], -1) @ M.T
    mx, my = (P[..., 0] / P[..., 2]).astype(np.float32), (P[..., 1] / P[..., 2]).astype(np.float32)
    truth = cv2.remap(scene, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    m = pano.sum(axis=2) > 0
    # compare after removing the global brightness difference (photos were shot darker/brighter)
    p, t = pano[m].astype(np.float64), truth[m].astype(np.float64)
    p *= t.mean() / max(p.mean(), 1e-6)
    mse = np.mean((p - t) ** 2)
    return float(10 * np.log10(255 ** 2 / max(mse, 1e-9)))


def eval_synthetic(root, scene_path):
    scene = cv2.imread(scene_path)
    sets = sorted(d for d in Path(root).iterdir() if d.is_dir())
    errs, errs_orb, order_ok, orb_ok = [], [], 0, 0
    psnr = {"none (no gain)": [], "feather + gain": [], "multiband + gain": []}
    for d in sets:
        gt = json.loads((d / "ground_truth.json").read_text())
        _, ims = load(d)
        res = stitch(ims, Options(projection="plane", crop=False))
        for k, H in res.to_ref.items():
            if k != res.ref:
                errs.append(corner_error(H, np.array(gt["gt_H"][f"{k},{res.ref}"]), ims[k].shape[:2]))
        order_ok += res.order in (gt["true_order"], gt["true_order"][::-1])
        try:
            ro = stitch(ims, Options(projection="plane", crop=False, features="orb", blend="none"))
            orb_ok += len(ro.to_ref) == len(ims)
            for k, H in ro.to_ref.items():
                if k != ro.ref:
                    errs_orb.append(corner_error(H, np.array(gt["gt_H"][f"{k},{ro.ref}"]), ims[k].shape[:2]))
        except RuntimeError:
            pass
        for name, opt in (("none (no gain)", Options(projection="plane", crop=False, blend="none", gain=False)),
                          ("feather + gain", Options(projection="plane", crop=False, blend="feather")),
                          ("multiband + gain", Options(projection="plane", crop=False, blend="multiband"))):
            r = stitch(ims, opt)
            psnr[name].append(mosaic_psnr(r, scene, gt))
    print(f"SYNTHETIC: {len(sets)} sets x {len(ims)} shuffled photos")
    print(f"  alignment error (photo corners vs truth): median {np.median(errs):.2f} px, "
          f"mean {np.mean(errs):.2f} px, max {np.max(errs):.2f} px")
    if errs_orb:
        print(f"  ORB instead of SIFT: all photos registered in {orb_ok}/{len(sets)} sets, "
              f"median {np.median(errs_orb):.2f} px, mean {np.mean(errs_orb):.2f} px")
    print(f"  order recovered from shuffled files: {order_ok}/{len(sets)}")
    for k, v in psnr.items():
        print(f"  mosaic PSNR, {k:18s}: {np.mean(v):.2f} dB")


def eval_real(folder, seed=0):
    files, ims = load(folder)
    perm = np.random.default_rng(seed).permutation(len(ims))
    shuffled = [ims[p] for p in perm]
    t = time.time()
    res = stitch(shuffled)
    dt = time.time() - t
    order = [int(perm[k]) for k in res.order]              # back to file indices
    adjacent = all(abs(a - b) == 1 for a, b in zip(order, order[1:]))
    inl = [e.n_inliers for e in res.edges]
    rmse = [e.rmse for e in res.edges]
    print(f"{Path(folder).name:12s} {len(ims)} photos | {res.projection:8s} | edges {len(res.edges):2d} | "
          f"inliers/edge {np.median(inl):5.0f} | RMSE {np.mean(rmse):.2f} px | order {order} "
          f"{'(sequence ok)' if adjacent else ''} | {dt:.1f} s | output {res.panorama.shape[1]}x{res.panorama.shape[0]}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", help="folder made by make_sets.py")
    ap.add_argument("--scene", help="the scene image used by make_sets.py")
    ap.add_argument("--real", nargs="*", default=[], help="folders of real photos")
    a = ap.parse_args()
    if a.synthetic:
        eval_synthetic(a.synthetic, a.scene)
    if a.real:
        print("REAL (input shuffled, order must be recovered)")
        for f in a.real:
            eval_real(f)


if __name__ == "__main__":
    main()

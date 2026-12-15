"""Command-line panorama stitcher.

Examples
  python run.py photos/                          # every image in the folder, any order -> output/panorama.jpg
  python run.py a.jpg b.jpg c.jpg -o out.jpg
  python run.py photos/ --blend feather --features orb
  python run.py photos/ --projection cylinder    # force cylindrical (wide, > ~120 deg)
  python run.py photos/ --debug                  # also save the match graph and pairwise matches
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from pano.features import detect, match
from pano.geometry import ransac_homography
from pano.stitch import Options, stitch

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect(inputs):
    files = []
    for p in map(Path, inputs):
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
    return files


def draw_matches(a, b, feat_kind="sift"):
    """Side-by-side view of one pair: green = RANSAC inliers, red = rejected matches."""
    s = 700 / max(a.shape[:2])
    a, b = (cv2.resize(x, None, fx=s, fy=s) for x in (a, b))
    fa, fb = detect(a, feat_kind), detect(b, feat_kind)
    pa, pb = match(fa, fb)
    _, inl = ransac_homography(pa, pb) if len(pa) >= 4 else (None, None)
    h = max(a.shape[0], b.shape[0])
    canvas = np.zeros((h, a.shape[1] + b.shape[1], 3), np.uint8)
    canvas[:a.shape[0], :a.shape[1]] = a
    canvas[:b.shape[0], a.shape[1]:] = b
    for k, (p, q) in enumerate(zip(pa, pb)):
        ok = inl is not None and inl[k]
        cv2.line(canvas, tuple(map(int, p)), (int(q[0] + a.shape[1]), int(q[1])),
                 (0, 200, 0) if ok else (0, 0, 255), 1, cv2.LINE_AA)
    return canvas, len(pa), 0 if inl is None else int(inl.sum())


def main(argv=None):
    ap = argparse.ArgumentParser(description="Panorama stitcher (SIFT/ORB + RANSAC + blending)")
    ap.add_argument("inputs", nargs="+", help="image files and/or folders, in any order")
    ap.add_argument("-o", "--output", default="output/panorama.jpg")
    ap.add_argument("--features", choices=["sift", "orb"], default="sift")
    ap.add_argument("--blend", choices=["multiband", "feather", "none"], default="multiband")
    ap.add_argument("--projection", choices=["auto", "plane", "cylinder"], default="auto")
    ap.add_argument("--no-gain", action="store_true", help="skip exposure compensation")
    ap.add_argument("--ratio", type=float, default=0.75, help="Lowe ratio test threshold")
    ap.add_argument("--size", type=int, default=1400, help="long side of each photo in the output, px")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args(argv)

    files = collect(a.inputs)
    if len(files) < 2:
        raise SystemExit("need at least 2 images")
    ims = [cv2.imread(str(f)) for f in files]
    bad = [str(f) for f, im in zip(files, ims) if im is None]
    if bad:
        raise SystemExit(f"cannot read: {', '.join(bad)}")

    opt = Options(features=a.features, blend=a.blend, projection=a.projection,
                  gain=not a.no_gain, ratio=a.ratio, compose_max=a.size)
    res = stitch(ims, opt)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), res.panorama, [cv2.IMWRITE_JPEG_QUALITY, 92])

    names = [files[k].name for k in res.order]
    print(f"{len(files)} photos -> {out} ({res.panorama.shape[1]}x{res.panorama.shape[0]})")
    print(f"projection: {res.projection}" + (f" (focal ~{res.focal:.0f} px)" if res.focal else ""))
    print(f"order found: {' -> '.join(names)}   reference: {files[res.ref].name}")
    for e in sorted(res.edges, key=lambda e: -e.n_inliers):
        print(f"  {files[e.i].name} <-> {files[e.j].name}: {e.n_inliers}/{e.n_matches} inliers, "
              f"RMSE {e.rmse:.2f} px")
    if res.dropped:
        print("not connected (no reliable overlap): " + ", ".join(files[k].name for k in res.dropped))
    print("time: " + ", ".join(f"{k} {v:.1f}s" for k, v in res.timings.items()))

    if a.debug:
        for i, j in zip(res.order, res.order[1:]):
            img, n, k = draw_matches(ims[i], ims[j], a.features)
            p = out.parent / f"matches_{files[i].stem}_{files[j].stem}.jpg"
            cv2.imwrite(str(p), img)
            print(f"  wrote {p} ({k}/{n} inliers)")


if __name__ == "__main__":
    main()

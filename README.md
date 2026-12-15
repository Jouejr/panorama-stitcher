# Landmark & Campus Panorama Stitcher

This tool stitches **any number of overlapping photos, in any order,** into one wide panorama. It finds which photos overlap and in what order by itself, aligns them with homographies, and blends the seams so they disappear. The core algorithms are written out step by step: RANSAC, DLT, inverse warping, spanning-tree ordering, gain compensation and multi-band blending. OpenCV is used only for SIFT/ORB features and pixel sampling.

![demo](docs/demo.webp)
*Top: 6 photos (OpenCV's `boat` test set). Bottom: the stitched result. The ~180° view switches to cylindrical projection automatically.*

## Key results

| Test | Result |
|------|--------|
| Synthetic sets with known camera rotations (10 sets × 5 shuffled photos) | alignment error **0.55 px** median (0.88 px mean); **10/10** orders recovered from shuffled files |
| SIFT vs ORB on the same sets | SIFT 0.55 px vs ORB 4.07 px median error, so SIFT is the default |
| Gain compensation + blending | mosaic PSNR **25.3 → 27.5 dB**; seams and brightness steps disappear |
| 3 real photo sets, input shuffled | all 16 photos registered; fitting error 0.4–1.4 px; ~5 s per set |

Full tables: [`docs/results.md`](docs/results.md).

## Run it

```bash
pip install -r requirements.txt
python run.py my_photos/                    # any order -> output/panorama.jpg
python run.py my_photos/ --debug            # also saves inlier/outlier match images per pair
python run.py my_photos/ --blend feather --features orb --projection cylinder
python -m pytest -q                         # 11 tests
```

**Taking photos:** stand in one spot and turn (don't walk). Leave **~40 % overlap** between shots, lock exposure if your phone allows, and avoid people walking through the overlap.

## Pipeline

| # | Stage | Technique | File |
|---|-------|-----------|------|
| 1 | Features | SIFT (or ORB) on a ~0.9 MP copy of each photo | `pano/features.py` |
| 2 | Matching | Brute-force k=2 nearest neighbours + **Lowe ratio test** (0.75): ambiguous matches (sky, water, repeated windows) are dropped | `pano/features.py` |
| 3 | Homography | **RANSAC** with an adaptive number of iterations, N = log(1−p)/log(1−w⁴), over a **normalized DLT** (SVD), then a refit on all inliers | `pano/geometry.py` |
| 4 | Which photos overlap | Every pair is tested; a pair counts only if inliers > 8 + 0.3 × matches (Brown & Lowe) | `pano/graph.py` |
| 5 | Order (stretch goal) | **Maximum spanning tree** of the overlap graph. The reference photo is the tree's centre, and homographies are chained along the tree. Works for rows and grids, and drops photos that don't belong | `pano/graph.py` |
| 6 | Projection | Plane, or **cylinder** when a plane would stretch too much. The focal length is estimated from the homographies themselves | `pano/stitch.py`, `pano/warp.py` |
| 7 | Warping | **Inverse warping**: each output pixel samples the source at H⁻¹p (bilinear), so there are no holes | `pano/warp.py` |
| 8 | Exposure | **Gain compensation**: one gain per photo, by least squares over all overlaps | `pano/blend.py` |
| 9 | Blending | **Multi-band** (5-level Laplacian pyramids, Voronoi seams) or **feather** (distance-transform weights) | `pano/blend.py` |

## Project layout

```
pano/geometry.py   DLT, RANSAC, focal from homography
pano/features.py   SIFT / ORB + ratio test
pano/graph.py      pairwise matching, spanning tree, reference choice, ordering
pano/warp.py       inverse warping, cylindrical projection
pano/blend.py      gain compensation, feather, multi-band
pano/stitch.py     the full pipeline
run.py             command-line tool     make_sets.py   synthetic sets with ground truth
evaluate.py        metrics               tests/
```

## Known limits

- **Moving the camera** (walking between shots) breaks the rotation-only assumption, so close objects ghost. Turn in place.
- **Moving people or cars** in an overlap can appear twice. Multi-band blending with seams helps, but it does not detect motion.
- **No bundle adjustment:** each homography is chained along the tree, so very long sequences (15+ photos) slowly drift.
- **Featureless overlap** (plain sky, a white wall) gives RANSAC too little to work with. Keep some detail in every overlap.

## Credits

Real test photos: the `boat`, `budapest` and `newspaper` sets from [opencv/opencv_extra](https://github.com/opencv/opencv_extra) (Apache 2.0). They are not included here. Get them with:
```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/opencv/opencv_extra && cd opencv_extra && git sparse-checkout set testdata/stitching
```

## License

MIT
